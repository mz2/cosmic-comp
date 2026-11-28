//! Private D-Bus interface the InputCapture portal backend drives.
//!
//! Only `xdg-desktop-portal-cosmic` may call it: it is the one that asks the
//! user for consent, and a capture session receives every key press once the
//! cursor crosses a barrier. Each method is handed to the compositor event
//! loop (see [`crate::input_capture`]) and the reply awaited here.

use std::os::unix::net::UnixStream;

use futures_channel::oneshot;
use smithay::reexports::calloop;
use zbus::{
    message::Header, names::WellKnownName, object_server::SignalEmitter, zvariant::OwnedFd,
};

use super::name_owners::NameOwners;

const OBJECT_PATH: &str = "/com/system76/CosmicComp/InputCapture";

static ALLOWED_NAMES: &[WellKnownName] = &[WellKnownName::from_static_str_unchecked(
    "org.freedesktop.impl.portal.desktop.cosmic",
)];

pub type Reply<T> = oneshot::Sender<Result<T, String>>;

/// A portal call, to be answered on the compositor event loop.
#[derive(Debug)]
pub enum Request {
    CreateSession {
        capabilities: u32,
        reply: Reply<String>,
    },
    GetZones {
        reply: Reply<(u32, Vec<(u32, u32, i32, i32)>)>,
    },
    SetBarriers {
        session_id: String,
        zone_set: u32,
        barriers: Vec<(u32, (i32, i32, i32, i32))>,
        reply: Reply<Vec<u32>>,
    },
    Enable {
        session_id: String,
        reply: Reply<()>,
    },
    Disable {
        session_id: String,
        reply: Reply<()>,
    },
    ConnectToEis {
        session_id: String,
        stream: UnixStream,
        reply: Reply<()>,
    },
    Release {
        session_id: String,
        activation_id: u32,
        cursor_position: (f64, f64),
        reply: Reply<()>,
    },
    Close {
        session_id: String,
        reply: Reply<()>,
    },
}

struct InputCapture {
    requests: calloop::channel::Sender<Request>,
    name_owners: NameOwners,
}

impl InputCapture {
    /// Check the caller, then run `request` on the event loop and await its reply.
    async fn call<T>(
        &self,
        header: &Header<'_>,
        request: impl FnOnce(Reply<T>) -> Request,
    ) -> zbus::fdo::Result<T> {
        let allowed = match header.sender() {
            Some(sender) => self.name_owners.check_owner(sender, ALLOWED_NAMES).await,
            None => false,
        };
        if !allowed {
            return Err(zbus::fdo::Error::AccessDenied("Access denied".into()));
        }

        let (tx, rx) = oneshot::channel();
        self.requests
            .send(request(tx))
            .map_err(|_| zbus::fdo::Error::Failed("Compositor event loop is gone".into()))?;
        rx.await
            .map_err(|_| zbus::fdo::Error::Failed("Request was dropped".into()))?
            .map_err(zbus::fdo::Error::Failed)
    }
}

#[zbus::interface(name = "com.system76.CosmicComp.InputCapture")]
impl InputCapture {
    async fn create_session(
        &self,
        capabilities: u32,
        #[zbus(header)] header: Header<'_>,
    ) -> zbus::fdo::Result<String> {
        self.call(&header, |reply| Request::CreateSession {
            capabilities,
            reply,
        })
        .await
    }

    async fn get_zones(
        &self,
        _session_id: &str,
        #[zbus(header)] header: Header<'_>,
    ) -> zbus::fdo::Result<(u32, Vec<(u32, u32, i32, i32)>)> {
        self.call(&header, |reply| Request::GetZones { reply })
            .await
    }

    async fn set_barriers(
        &self,
        session_id: String,
        zone_set: u32,
        barriers: Vec<(u32, (i32, i32, i32, i32))>,
        #[zbus(header)] header: Header<'_>,
    ) -> zbus::fdo::Result<Vec<u32>> {
        self.call(&header, |reply| Request::SetBarriers {
            session_id,
            zone_set,
            barriers,
            reply,
        })
        .await
    }

    async fn enable(
        &self,
        session_id: String,
        #[zbus(header)] header: Header<'_>,
    ) -> zbus::fdo::Result<()> {
        self.call(&header, |reply| Request::Enable { session_id, reply })
            .await
    }

    async fn disable(
        &self,
        session_id: String,
        #[zbus(header)] header: Header<'_>,
    ) -> zbus::fdo::Result<()> {
        self.call(&header, |reply| Request::Disable { session_id, reply })
            .await
    }

    #[zbus(name = "ConnectToEIS")]
    async fn connect_to_eis(
        &self,
        session_id: String,
        #[zbus(header)] header: Header<'_>,
    ) -> zbus::fdo::Result<OwnedFd> {
        let (comp_stream, client_stream) = UnixStream::pair().map_err(|err| {
            zbus::fdo::Error::Failed(format!("Failed to create socket pair: {err}"))
        })?;
        self.call(&header, |reply| Request::ConnectToEis {
            session_id,
            stream: comp_stream,
            reply,
        })
        .await?;
        Ok(std::os::fd::OwnedFd::from(client_stream).into())
    }

    async fn release(
        &self,
        session_id: String,
        activation_id: u32,
        cursor_position: (f64, f64),
        #[zbus(header)] header: Header<'_>,
    ) -> zbus::fdo::Result<()> {
        self.call(&header, |reply| Request::Release {
            session_id,
            activation_id,
            cursor_position,
            reply,
        })
        .await
    }

    async fn close(
        &self,
        session_id: String,
        #[zbus(header)] header: Header<'_>,
    ) -> zbus::fdo::Result<()> {
        self.call(&header, |reply| Request::Close { session_id, reply })
            .await
    }

    #[zbus(signal)]
    async fn activated(
        ctx: SignalEmitter<'_>,
        session_id: String,
        barrier_id: u32,
        activation_id: u32,
        cursor_position: (f64, f64),
    ) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn deactivated(
        ctx: SignalEmitter<'_>,
        session_id: String,
        activation_id: u32,
    ) -> zbus::Result<()>;
}

/// Registers the interface and emits its signals from the event loop.
#[derive(Debug)]
pub struct InputCaptureState {
    conn: zbus::Connection,
    executor: calloop::futures::Scheduler<()>,
}

impl InputCaptureState {
    /// Register `com.system76.CosmicComp.InputCapture` on the shared session connection.
    pub async fn new(
        conn: &zbus::Connection,
        name_owners: &NameOwners,
        requests: calloop::channel::Sender<Request>,
        executor: &calloop::futures::Scheduler<()>,
    ) -> zbus::Result<Self> {
        let input_capture = InputCapture {
            requests,
            name_owners: name_owners.clone(),
        };
        conn.object_server().at(OBJECT_PATH, input_capture).await?;
        Ok(Self {
            conn: conn.clone(),
            executor: executor.clone(),
        })
    }

    pub fn activated(
        &self,
        session_id: String,
        barrier_id: u32,
        activation_id: u32,
        cursor_position: (f64, f64),
    ) {
        let ctx = SignalEmitter::new(&self.conn, OBJECT_PATH).unwrap();
        let future =
            InputCapture::activated(ctx, session_id, barrier_id, activation_id, cursor_position);
        let _ = self.executor.schedule(async {
            let _ = future.await;
        });
    }

    pub fn deactivated(&self, session_id: String, activation_id: u32) {
        let ctx = SignalEmitter::new(&self.conn, OBJECT_PATH).unwrap();
        let future = InputCapture::deactivated(ctx, session_id, activation_id);
        let _ = self.executor.schedule(async {
            let _ = future.await;
        });
    }
}
