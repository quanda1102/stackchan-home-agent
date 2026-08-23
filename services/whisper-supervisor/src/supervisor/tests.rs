use std::{fs, os::unix::fs::PermissionsExt};

use reqwest::header::HeaderValue;
use uuid::Uuid;

use super::*;

const FAKE_WORKER: &str = r#"#!/usr/bin/env python3
import argparse
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--port', type=int, required=True)
args, _ = parser.parse_known_args()

class Handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get('content-length', '0'))
        self.rfile.read(length)
        time.sleep(60)
        body = b'{"text":"stale"}'
        self.send_response(200)
        self.send_header('content-type', 'application/json')
        self.send_header('content-length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass

ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
"#;

#[tokio::test]
async fn cancellation_reaps_worker_before_ack_and_restores_pool() {
    let temporary = std::env::temp_dir().join(format!("agentrs-whisper-{}", Uuid::new_v4()));
    fs::create_dir(&temporary).expect("create test directory");
    let worker_binary = temporary.join("fake-whisper-worker.py");
    fs::write(&worker_binary, FAKE_WORKER).expect("write fake worker");
    let mut permissions = fs::metadata(&worker_binary)
        .expect("fake worker metadata")
        .permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&worker_binary, permissions).expect("make fake worker executable");
    let port = reserve_port().await;
    let supervisor = WhisperSupervisor::start(SupervisorConfig {
        worker_count: 1,
        queue_capacity: 1,
        terminal_job_limit: 4,
        worker_binary,
        model_name: "medium".into(),
        device: "cpu".into(),
        compute_type: "int8".into(),
        language: "auto".into(),
        threads: 1,
        worker_port_base: port,
    })
    .await
    .expect("start supervisor");

    let request_supervisor = Arc::clone(&supervisor);
    let request = tokio::spawn(async move {
        request_supervisor
            .transcribe(
                "asr:test-turn".into(),
                "test-session".into(),
                "test-turn".into(),
                HeaderValue::from_static("multipart/form-data; boundary=test"),
                bytes::Bytes::from_static(b"--test--"),
            )
            .await
    });
    time::timeout(Duration::from_secs(2), async {
        loop {
            if supervisor
                .inspect("asr:test-turn")
                .await
                .is_ok_and(|job| job.state == JobState::Running)
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("job did not start");

    let started = Instant::now();
    let cancelled = supervisor
        .cancel("asr:test-turn", "test")
        .await
        .expect("cancel job");
    assert!(started.elapsed() < Duration::from_millis(500));
    assert_eq!(cancelled.state, JobState::Cancelled);
    assert!(cancelled.resource_reclaimed);
    assert!(
        cancelled
            .cancel_latency_ms
            .is_some_and(|latency| latency < 500)
    );
    assert!(matches!(
        request.await.expect("join request"),
        Err(SupervisorError::Cancelled)
    ));
    time::timeout(Duration::from_secs(2), async {
        while supervisor.ready_count() != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("replacement worker did not restore pool");

    supervisor.shutdown().await;
    fs::remove_dir_all(temporary).expect("remove test directory");
}

async fn reserve_port() -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("reserve worker port");
    listener.local_addr().expect("reserved address").port()
}
