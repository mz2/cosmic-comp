//! Compositor side of the InputCapture portal: capture sessions, pointer
//! barriers, and the EIS connection that captured input is forwarded to.
//!
//! All state here lives on the compositor event loop. The D-Bus interface in
//! [`crate::dbus::input_capture`] hands each portal request over a calloop
//! channel to [`State::handle_input_capture_request`] and awaits the reply, so
//! nothing is shared across threads.

use std::{
    collections::HashMap,
    os::unix::net::UnixStream,
    time::{Duration, Instant},
};

use smithay::{
    backend::input::{
        Axis, ButtonState, Event, InputBackend, InputEvent, InputTime, KeyState, KeyboardKeyEvent,
        PointerAxisEvent, PointerButtonEvent, PointerMotionEvent,
    },
    input::pointer::MotionEvent,
    reexports::{
        calloop,
        reis::{
            self,
            calloop::{EisRequestSource, EisRequestSourceEvent},
            request::{DeviceCapability, EisRequest},
        },
    },
    utils::{Logical, Point, SERIAL_COUNTER},
};
use tracing::{debug, info, trace, warn};

use crate::{dbus::input_capture::Request, state::State, utils::prelude::OutputExt};

/// A Release this soon after activation is treated as spurious. Deskflow warps
/// the cursor to the barrier when it is activated, which makes its own screen
/// detection call Release within a few milliseconds.
const SPURIOUS_RELEASE_WINDOW: Duration = Duration::from_millis(20);

/// Barrier: an axis-aligned line segment, in global logical coordinates.
#[derive(Debug, Clone)]
pub struct Barrier {
    pub id: u32,
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
}

/// Zone: one output's area, in global logical coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct Zone {
    pub width: u32,
    pub height: u32,
    pub x: i32,
    pub y: i32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CaptureSessionState {
    Created,
    Disabled,
    Enabled,
    Activated,
}

/// The EIS sender context a session forwards captured input to.
pub struct EisConnection {
    pub connection: reis::request::Connection,
    pub seat: reis::request::Seat,
    pub pointer_device: reis::request::Device,
    pub keyboard_device: reis::request::Device,
    /// Sequence number for `start_emulating`
    pub sequence: u32,
}

impl std::fmt::Debug for EisConnection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EisConnection")
            .field("sequence", &self.sequence)
            .finish_non_exhaustive()
    }
}

impl EisConnection {
    fn start(&mut self) {
        self.sequence += 1;
        self.pointer_device.resumed();
        self.keyboard_device.resumed();
        self.pointer_device.start_emulating(self.sequence);
        self.keyboard_device.start_emulating(self.sequence);
        let _ = self.connection.flush();
    }

    fn stop(&self) {
        self.pointer_device.stop_emulating();
        self.keyboard_device.stop_emulating();
        self.pointer_device.paused();
        self.keyboard_device.paused();
        let _ = self.connection.flush();
    }
}

#[derive(Debug)]
pub struct CaptureSession {
    pub state: CaptureSessionState,
    pub capabilities: u32,
    pub barriers: Vec<Barrier>,
    pub zone_set: u32,
    pub activation_id: u32,
    pub eis_connection: Option<EisConnection>,
    /// When the session was last activated, to ignore spurious Release calls
    pub activated_at: Option<Instant>,
}

#[derive(Debug)]
pub struct InputCaptureState {
    pub sessions: HashMap<String, CaptureSession>,
    /// The session currently receiving all input, if any
    pub active_session: Option<String>,
    /// Bumped whenever `zones` changes; barriers must name the current one
    pub zone_set: u32,
    pub zones: Vec<Zone>,
    next_activation_id: u32,
    next_session_id: u64,
}

impl Default for InputCaptureState {
    fn default() -> Self {
        Self {
            sessions: HashMap::new(),
            active_session: None,
            zone_set: 1,
            zones: Vec::new(),
            next_activation_id: 0,
            next_session_id: 0,
        }
    }
}

impl InputCaptureState {
    fn session_mut(&mut self, session_id: &str) -> Result<&mut CaptureSession, String> {
        self.sessions
            .get_mut(session_id)
            .ok_or_else(|| format!("Session not found: {session_id}"))
    }

    /// Replace the zones, bumping `zone_set` only if they changed.
    fn set_zones(&mut self, zones: Vec<Zone>) {
        if zones != self.zones {
            self.zones = zones;
            self.zone_set += 1;
        }
    }

    /// Find the first barrier of an enabled session crossed by a pointer moving
    /// from `from` to `to`. Returns (barrier id, session id, crossing point).
    fn barrier_crossing(
        &self,
        from: (f64, f64),
        to: (f64, f64),
    ) -> Option<(u32, String, (f64, f64))> {
        self.sessions
            .iter()
            .filter(|(_, session)| session.state == CaptureSessionState::Enabled)
            .find_map(|(session_id, session)| {
                session.barriers.iter().find_map(|barrier| {
                    line_segment_intersection(
                        from,
                        to,
                        (barrier.x1 as f64, barrier.y1 as f64),
                        (barrier.x2 as f64, barrier.y2 as f64),
                    )
                    .map(|point| (barrier.id, session_id.clone(), point))
                })
            })
    }
}

/// Intersection point of segments p1→p2 and p3→p4, if they intersect.
fn line_segment_intersection(
    p1: (f64, f64),
    p2: (f64, f64),
    p3: (f64, f64),
    p4: (f64, f64),
) -> Option<(f64, f64)> {
    let d1x = p2.0 - p1.0;
    let d1y = p2.1 - p1.1;
    let d2x = p4.0 - p3.0;
    let d2y = p4.1 - p3.1;

    let denom = d1x * d2y - d1y * d2x;
    if denom.abs() < 1e-10 {
        // Parallel
        return None;
    }

    let t = ((p3.0 - p1.0) * d2y - (p3.1 - p1.1) * d2x) / denom;
    let u = ((p3.0 - p1.0) * d1y - (p3.1 - p1.1) * d1x) / denom;

    if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
        Some((p1.0 + t * d1x, p1.1 + t * d1y))
    } else {
        None
    }
}

impl State {
    pub fn handle_input_capture_request(&mut self, request: Request) {
        match request {
            Request::CreateSession {
                capabilities,
                reply,
            } => {
                let _ = reply.send(Ok(self.input_capture_create_session(capabilities)));
            }
            Request::GetZones { reply } => {
                self.update_input_capture_zones();
                let ic = &self.common.input_capture;
                let zones = ic
                    .zones
                    .iter()
                    .map(|z| (z.width, z.height, z.x, z.y))
                    .collect();
                let _ = reply.send(Ok((ic.zone_set, zones)));
            }
            Request::SetBarriers {
                session_id,
                zone_set,
                barriers,
                reply,
            } => {
                let _ =
                    reply.send(self.input_capture_set_barriers(&session_id, zone_set, barriers));
            }
            Request::Enable { session_id, reply } => {
                let result =
                    self.common
                        .input_capture
                        .session_mut(&session_id)
                        .and_then(|session| match session.state {
                            CaptureSessionState::Created | CaptureSessionState::Disabled => {
                                session.state = CaptureSessionState::Enabled;
                                debug!(session_id, "Input capture session enabled");
                                Ok(())
                            }
                            state => Err(format!("Invalid state for Enable: {state:?}")),
                        });
                let _ = reply.send(result);
            }
            Request::Disable { session_id, reply } => {
                let result = self.input_capture_disable(&session_id);
                let _ = reply.send(result);
            }
            Request::ConnectToEis {
                session_id,
                stream,
                reply,
            } => {
                let _ = reply.send(self.input_capture_connect_eis(session_id, stream));
            }
            Request::Release {
                session_id,
                activation_id,
                cursor_position,
                reply,
            } => {
                let result =
                    self.input_capture_release(&session_id, activation_id, cursor_position);
                let _ = reply.send(result);
            }
            Request::Close { session_id, reply } => {
                let ic = &mut self.common.input_capture;
                if ic.active_session.as_deref() == Some(session_id.as_str()) {
                    ic.active_session = None;
                }
                if let Some(session) = ic.sessions.remove(&session_id)
                    && let Some(eis) = &session.eis_connection
                {
                    eis.stop();
                }
                debug!(session_id, "Input capture session closed");
                let _ = reply.send(Ok(()));
            }
        }
    }

    fn input_capture_create_session(&mut self, capabilities: u32) -> String {
        self.update_input_capture_zones();
        let ic = &mut self.common.input_capture;

        // Drop sessions that never got an EIS connection, or were disabled and
        // left without barriers, so they can't interfere with barrier detection.
        ic.sessions.retain(|id, session| {
            let stale = session.eis_connection.is_none()
                || (session.state == CaptureSessionState::Disabled && session.barriers.is_empty());
            if stale {
                debug!(session_id = %id, "Removing stale input capture session");
            }
            !stale
        });
        if let Some(active) = &ic.active_session
            && !ic.sessions.contains_key(active)
        {
            ic.active_session = None;
        }

        ic.next_session_id += 1;
        let session_id = format!("input_capture_{}", ic.next_session_id);
        ic.sessions.insert(
            session_id.clone(),
            CaptureSession {
                state: CaptureSessionState::Created,
                capabilities,
                barriers: Vec::new(),
                zone_set: ic.zone_set,
                activation_id: 0,
                eis_connection: None,
                activated_at: None,
            },
        );
        info!(session_id, capabilities, "Input capture session created");
        session_id
    }

    fn input_capture_set_barriers(
        &mut self,
        session_id: &str,
        zone_set: u32,
        barriers: Vec<(u32, (i32, i32, i32, i32))>,
    ) -> Result<Vec<u32>, String> {
        let ic = &mut self.common.input_capture;
        if ic.zone_set != zone_set {
            return Err("Zone set mismatch".into());
        }
        let session = ic.session_mut(session_id)?;

        let mut failed = Vec::new();
        session.barriers = barriers
            .into_iter()
            .filter_map(|(id, (x1, y1, x2, y2))| {
                // Must be axis-aligned and not a single point
                let axis_aligned = x1 == x2 || y1 == y2;
                let is_point = x1 == x2 && y1 == y2;
                if axis_aligned && !is_point {
                    Some(Barrier { id, x1, y1, x2, y2 })
                } else {
                    failed.push(id);
                    None
                }
            })
            .collect();
        session.zone_set = zone_set;

        debug!(
            session_id,
            barriers = ?session.barriers,
            failed = ?failed,
            "Input capture barriers set"
        );
        Ok(failed)
    }

    fn input_capture_disable(&mut self, session_id: &str) -> Result<(), String> {
        let ic = &mut self.common.input_capture;
        let session = ic.session_mut(session_id)?;
        let was_active = session.state == CaptureSessionState::Activated;
        let activation_id = session.activation_id;
        session.state = CaptureSessionState::Disabled;
        session.activated_at = None;
        if was_active {
            // Disabling an activated session must hand input back to the compositor.
            if let Some(eis) = &session.eis_connection {
                eis.stop();
            }
            ic.active_session = None;
            if let Some(dbus) = self.common.dbus_state.input_capture() {
                dbus.deactivated(session_id.to_string(), activation_id);
            }
        }
        debug!(session_id, "Input capture session disabled");
        Ok(())
    }

    fn input_capture_release(
        &mut self,
        session_id: &str,
        activation_id: u32,
        cursor_position: (f64, f64),
    ) -> Result<(), String> {
        let ic = &mut self.common.input_capture;
        let session = ic.session_mut(session_id)?;

        if session.state == CaptureSessionState::Activated {
            // A stale activation id belongs to an earlier cycle.
            if activation_id != session.activation_id {
                debug!(
                    session_id,
                    got = activation_id,
                    expected = session.activation_id,
                    "Ignoring Release with stale activation_id"
                );
                return Ok(());
            }
            if session
                .activated_at
                .is_some_and(|at| at.elapsed() < SPURIOUS_RELEASE_WINDOW)
            {
                debug!(session_id, "Ignoring Release right after activation");
                return Ok(());
            }
        }

        // Back to Enabled: barriers stay armed for the next crossing.
        session.state = CaptureSessionState::Enabled;
        session.activated_at = None;
        if let Some(eis) = &session.eis_connection {
            eis.stop();
        }
        if ic.active_session.as_deref() == Some(session_id) {
            ic.active_session = None;
        }
        if let Some(dbus) = self.common.dbus_state.input_capture() {
            dbus.deactivated(session_id.to_string(), activation_id);
        }

        // Warp the cursor to where the client says it re-entered.
        let seat = self.common.shell.read().seats.last_active().clone();
        if let Some(ptr) = seat.get_pointer() {
            ptr.motion(
                self,
                None,
                &MotionEvent {
                    location: Point::<f64, Logical>::from(cursor_position),
                    serial: SERIAL_COUNTER.next_serial(),
                    time: InputTime::now(),
                },
            );
            ptr.frame(self);
        }
        debug!(
            session_id,
            activation_id,
            ?cursor_position,
            "Input capture released"
        );
        Ok(())
    }

    fn input_capture_connect_eis(
        &mut self,
        session_id: String,
        stream: UnixStream,
    ) -> Result<(), String> {
        if !self.common.input_capture.sessions.contains_key(&session_id) {
            return Err(format!("Session not found: {session_id}"));
        }
        let context = reis::eis::Context::new(stream)
            .map_err(|err| format!("Failed to create EIS context: {err}"))?;
        let source = EisRequestSource::new(context, 1);

        self.common
            .event_loop_handle
            .insert_source(source, move |event, connection, state: &mut State| {
                match event {
                    Ok(EisRequestSourceEvent::Connected) => {
                        setup_eis_devices(&mut state.common.input_capture, &session_id, connection);
                    }
                    Ok(EisRequestSourceEvent::Request(EisRequest::Disconnect)) => {
                        info!(
                            session_id,
                            "EIS client disconnected, ending input capture session"
                        );
                        let ic = &mut state.common.input_capture;
                        if ic.active_session.as_deref() == Some(session_id.as_str()) {
                            ic.active_session = None;
                        }
                        ic.sessions.remove(&session_id);
                    }
                    Ok(EisRequestSourceEvent::Request(request)) => {
                        // We are the sender; nothing to act on.
                        trace!(session_id, ?request, "Ignoring EIS request");
                    }
                    Err(err) => {
                        warn!(session_id, %err, "EIS error, releasing input capture");
                        let ic = &mut state.common.input_capture;
                        if ic.active_session.as_deref() == Some(session_id.as_str()) {
                            ic.active_session = None;
                        }
                    }
                }
                Ok(calloop::PostAction::Continue)
            })
            .map_err(|err| format!("Failed to register EIS source: {err}"))?;
        Ok(())
    }

    /// Refresh the zones from the current output layout.
    pub fn update_input_capture_zones(&mut self) {
        let zones = self
            .common
            .shell
            .read()
            .outputs()
            .map(|output| {
                let geo = output.geometry();
                Zone {
                    width: geo.size.w as u32,
                    height: geo.size.h as u32,
                    x: geo.loc.x,
                    y: geo.loc.y,
                }
            })
            .collect();
        self.common.input_capture.set_zones(zones);
    }

    /// Called for each relative pointer motion while no capture is active. If
    /// the motion crosses an enabled barrier, activates that session and
    /// returns the crossing point the cursor should stop at.
    pub fn input_capture_check_barriers(
        &mut self,
        from: Point<f64, Logical>,
        to: Point<f64, Logical>,
    ) -> Option<Point<f64, Logical>> {
        let ic = &mut self.common.input_capture;
        if ic.active_session.is_some() || ic.sessions.is_empty() {
            return None;
        }
        let (barrier_id, session_id, crossing) =
            ic.barrier_crossing((from.x, from.y), (to.x, to.y))?;

        ic.next_activation_id += 1;
        let activation_id = ic.next_activation_id;
        let session = ic.sessions.get_mut(&session_id)?;
        // Without an EIS connection the captured input would go nowhere.
        let Some(eis) = session.eis_connection.as_mut() else {
            debug!(
                session_id,
                "Barrier crossed before EIS connected, not activating"
            );
            return None;
        };
        eis.start();
        session.state = CaptureSessionState::Activated;
        session.activation_id = activation_id;
        session.activated_at = Some(Instant::now());
        ic.active_session = Some(session_id.clone());

        info!(
            barrier_id,
            session_id, activation_id, "Input capture activated"
        );
        if let Some(dbus) = self.common.dbus_state.input_capture() {
            dbus.activated(session_id, barrier_id, activation_id, crossing);
        }
        Some(Point::from(crossing))
    }

    /// While a capture session is active, send `event` to its EIS client
    /// instead of processing it. Returns `true` if the event was consumed.
    ///
    /// Super+Shift+Escape always ends the capture, so input can't get stuck.
    pub fn input_capture_forward<B: InputBackend>(&mut self, event: &InputEvent<B>) -> bool
    where
        <B as InputBackend>::Device: 'static,
    {
        let Some(session_id) = self.common.input_capture.active_session.clone() else {
            return false;
        };

        if let InputEvent::Keyboard { event, .. } = event
            // xkb keycode 9 is Escape (evdev 1)
            && event.key_code().raw() == 9
            && event.state() == KeyState::Pressed
        {
            let seat = self.common.shell.read().seats.last_active().clone();
            let mods = seat.get_keyboard().unwrap().modifier_state();
            if mods.logo && mods.shift {
                warn!(
                    session_id,
                    "Input capture force-disabled with Super+Shift+Escape"
                );
                let _ = self.input_capture_disable(&session_id);
                return true;
            }
        }

        let ic = &mut self.common.input_capture;
        let forwarded = ic
            .sessions
            .get(&session_id)
            .and_then(|session| session.eis_connection.as_ref())
            .is_some_and(|eis| forward_to_eis(event, eis));
        if !forwarded {
            // Session or EIS connection is gone: give input back to the
            // compositor and let it handle this event normally.
            warn!(session_id, "Input capture lost its EIS client, releasing");
            ic.active_session = None;
        }
        forwarded
    }
}

/// Create the seat and devices once the EIS handshake completes.
fn setup_eis_devices(
    ic: &mut InputCaptureState,
    session_id: &str,
    connection: &mut reis::request::Connection,
) {
    let Some(session) = ic.sessions.get_mut(session_id) else {
        return;
    };

    let seat = connection.add_seat(
        Some("default"),
        DeviceCapability::Pointer
            | DeviceCapability::Keyboard
            | DeviceCapability::Button
            | DeviceCapability::Scroll,
    );

    let zones = ic.zones.clone();
    let pointer_device = seat.add_device(
        Some("pointer"),
        reis::eis::device::DeviceType::Virtual,
        DeviceCapability::Pointer | DeviceCapability::Button | DeviceCapability::Scroll,
        move |device| {
            // Tell the client the screen geometry
            for zone in &zones {
                device
                    .device()
                    .region(zone.x as u32, zone.y as u32, zone.width, zone.height, 1.0);
            }
        },
    );
    let keyboard_device = seat.add_device(
        Some("keyboard"),
        reis::eis::device::DeviceType::Virtual,
        DeviceCapability::Keyboard.into(),
        |_| {},
    );

    if let Err(err) = connection.flush() {
        warn!(session_id, %err, "Failed to flush EIS connection after setup");
        return;
    }

    session.eis_connection = Some(EisConnection {
        connection: connection.clone(),
        seat,
        pointer_device,
        keyboard_device,
        sequence: 0,
    });
    info!(session_id, "EIS client connected");
}

/// Send one input event to the EIS client. Returns `false` if the connection
/// is broken or cannot carry this kind of event.
fn forward_to_eis<B: InputBackend>(event: &InputEvent<B>, eis: &EisConnection) -> bool {
    match event {
        InputEvent::PointerMotion { event, .. } => {
            let Some(pointer) = eis.pointer_device.interface::<reis::eis::Pointer>() else {
                return false;
            };
            let delta = event.delta();
            pointer.motion_relative(delta.x as f32, delta.y as f32);
            eis.pointer_device.frame(event.time().micros());
        }
        InputEvent::Keyboard { event, .. } => {
            let Some(keyboard) = eis.keyboard_device.interface::<reis::eis::Keyboard>() else {
                return true;
            };
            let state = match event.state() {
                KeyState::Pressed => reis::eis::keyboard::KeyState::Press,
                KeyState::Released => reis::eis::keyboard::KeyState::Released,
            };
            // smithay gives xkb keycodes (evdev + 8); EIS wants evdev.
            keyboard.key(event.key_code().raw().saturating_sub(8), state);
            eis.keyboard_device.frame(event.time().micros());
        }
        InputEvent::PointerButton { event, .. } => {
            let Some(button) = eis.pointer_device.interface::<reis::eis::Button>() else {
                return true;
            };
            let state = match event.state() {
                ButtonState::Pressed => reis::eis::button::ButtonState::Press,
                ButtonState::Released => reis::eis::button::ButtonState::Released,
            };
            button.button(event.button_code(), state);
            eis.pointer_device.frame(event.time().micros());
        }
        InputEvent::PointerAxis { event, .. } => {
            let Some(scroll) = eis.pointer_device.interface::<reis::eis::Scroll>() else {
                return true;
            };
            let h = event.amount(Axis::Horizontal).unwrap_or(0.0) as f32;
            let v = event.amount(Axis::Vertical).unwrap_or(0.0) as f32;
            if h == 0.0 && v == 0.0 {
                return true;
            }
            scroll.scroll(h, v);
            eis.pointer_device.frame(event.time().micros());
        }
        // Touch, tablet, gestures, etc. are swallowed while captured.
        _ => return true,
    }
    eis.connection.flush().is_ok()
}
