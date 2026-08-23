use std::{
    collections::{HashMap, VecDeque},
    path::PathBuf,
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use reqwest::{Client, StatusCode, Url, header::HeaderValue};
use thiserror::Error;
use tokio::{
    process::{Child, Command},
    sync::{Mutex, Semaphore, mpsc},
    time,
};

use super::contract::{JobResponse, JobState};

const SERVICE_NAME: &str = "agentrs-whisper";
const WORKER_START_TIMEOUT: Duration = Duration::from_secs(120);
const WORKER_EXIT_TIMEOUT: Duration = Duration::from_millis(500);
const TERMINAL_WAIT_TIMEOUT: Duration = Duration::from_secs(1);

#[derive(Debug, Clone)]
pub struct SupervisorConfig {
    pub worker_count: usize,
    pub queue_capacity: usize,
    pub terminal_job_limit: usize,
    pub worker_binary: PathBuf,
    pub model_name: String,
    pub device: String,
    pub compute_type: String,
    pub language: String,
    pub threads: usize,
    pub worker_port_base: u16,
}

impl SupervisorConfig {
    pub fn from_env() -> Result<Self, SupervisorError> {
        let worker_count = parse_env("WHISPER_WORKER_COUNT", 2)?;
        let queue_capacity = parse_env("WHISPER_QUEUE_CAPACITY", 8)?;
        let terminal_job_limit = parse_env("WHISPER_TERMINAL_JOB_LIMIT", 1000)?;
        if worker_count == 0 || queue_capacity < worker_count || terminal_job_limit == 0 {
            return Err(SupervisorError::Config(
                "worker count and terminal limit must be positive; queue capacity must cover all workers"
                    .into(),
            ));
        }
        let worker_port_base = parse_env("WHISPER_WORKER_PORT_BASE", 18_082_u16)?;
        let last_port = usize::from(worker_port_base)
            .checked_add(worker_count)
            .ok_or_else(|| SupervisorError::Config("worker port range overflow".into()))?;
        if last_port > usize::from(u16::MAX) {
            return Err(SupervisorError::Config("worker port range overflow".into()));
        }
        Ok(Self {
            worker_count,
            queue_capacity,
            terminal_job_limit,
            worker_binary: std::env::var("WHISPER_WORKER_BINARY")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("/usr/local/bin/faster-whisper-worker")),
            model_name: std::env::var("WHISPER_MODEL_NAME").unwrap_or_else(|_| "medium".into()),
            device: std::env::var("WHISPER_DEVICE").unwrap_or_else(|_| "cpu".into()),
            compute_type: std::env::var("WHISPER_COMPUTE_TYPE").unwrap_or_else(|_| "int8".into()),
            language: std::env::var("WHISPER_LANGUAGE").unwrap_or_else(|_| "auto".into()),
            threads: parse_env("WHISPER_THREADS", 4)?,
            worker_port_base,
        })
    }
}

fn parse_env<T>(name: &str, default: T) -> Result<T, SupervisorError>
where
    T: std::str::FromStr + ToString,
    T::Err: std::fmt::Display,
{
    std::env::var(name)
        .unwrap_or_else(|_| default.to_string())
        .parse::<T>()
        .map_err(|error| SupervisorError::Config(format!("{name}: {error}")))
}

struct Worker {
    slot: usize,
    generation: u64,
    endpoint: Url,
    child: Mutex<Child>,
}

struct Job {
    response: JobResponse,
    cancel_requested_at: Option<Instant>,
    worker: Option<Arc<Worker>>,
}

pub struct WhisperSupervisor {
    config: SupervisorConfig,
    client: Client,
    generation: AtomicU64,
    ready_count: AtomicUsize,
    ready_sender: mpsc::Sender<Arc<Worker>>,
    ready_receiver: Mutex<mpsc::Receiver<Arc<Worker>>>,
    job_slots: Arc<Semaphore>,
    workers: Mutex<HashMap<u64, Arc<Worker>>>,
    jobs: Mutex<HashMap<String, Arc<Mutex<Job>>>>,
    terminal_jobs: Mutex<VecDeque<String>>,
}

impl WhisperSupervisor {
    pub async fn start(config: SupervisorConfig) -> Result<Arc<Self>, SupervisorError> {
        let client = Client::builder()
            .timeout(Duration::from_secs(120))
            .build()?;
        let (ready_sender, ready_receiver) = mpsc::channel(config.worker_count);
        let job_slots = Arc::new(Semaphore::new(config.queue_capacity));
        let supervisor = Arc::new(Self {
            config,
            client,
            generation: AtomicU64::new(0),
            ready_count: AtomicUsize::new(0),
            ready_sender,
            ready_receiver: Mutex::new(ready_receiver),
            job_slots,
            workers: Mutex::new(HashMap::new()),
            jobs: Mutex::new(HashMap::new()),
            terminal_jobs: Mutex::new(VecDeque::new()),
        });
        for slot in 0..supervisor.config.worker_count {
            supervisor.spawn_and_enqueue_worker(slot).await?;
        }
        tracing::info!(
            service = SERVICE_NAME,
            component = "asr.supervisor",
            event = "asr.supervisor_ready",
            outcome = "ok",
            ready_workers = supervisor.ready_count(),
            "Whisper supervisor ready"
        );
        Ok(supervisor)
    }

    pub fn ready_count(&self) -> usize {
        self.ready_count.load(Ordering::Acquire)
    }

    pub fn worker_count(&self) -> usize {
        self.config.worker_count
    }

    pub async fn transcribe(
        self: &Arc<Self>,
        job_id: String,
        session_id: String,
        turn_id: String,
        content_type: HeaderValue,
        body: bytes::Bytes,
    ) -> Result<(StatusCode, HeaderValue, bytes::Bytes), SupervisorError> {
        let _job_slot = Arc::clone(&self.job_slots)
            .try_acquire_owned()
            .map_err(|_| SupervisorError::QueueFull)?;
        let started = Instant::now();
        let job = Arc::new(Mutex::new(Job {
            response: JobResponse {
                job_id: job_id.clone(),
                session_id,
                turn_id,
                state: JobState::Queued,
                resource_reclaimed: false,
                cancel_latency_ms: None,
                worker_generation: None,
                error: None,
            },
            cancel_requested_at: None,
            worker: None,
        }));
        {
            let mut jobs = self.jobs.lock().await;
            if let Some(existing) = jobs.get(&job_id)
                && !existing.lock().await.response.state.is_terminal()
            {
                return Err(SupervisorError::DuplicateJob(job_id));
            }
            jobs.insert(job_id.clone(), Arc::clone(&job));
        }
        self.log_job("asr.job_queued", "queued", &job).await;
        let worker = self.acquire_worker().await?;
        {
            let mut current = job.lock().await;
            if current.response.state == JobState::Cancelled {
                self.enqueue_worker(worker).await?;
                return Err(SupervisorError::Cancelled);
            }
            current.response.state = JobState::Running;
            current.response.worker_generation = Some(worker.generation);
            current.worker = Some(Arc::clone(&worker));
        }
        self.log_job("asr.job_started", "started", &job).await;
        let result = self
            .client
            .post(worker.endpoint.clone())
            .header(reqwest::header::CONTENT_TYPE, content_type)
            .body(body)
            .send()
            .await;
        match result {
            Ok(response) => {
                let status = response.status();
                let response_type = response
                    .headers()
                    .get(reqwest::header::CONTENT_TYPE)
                    .cloned()
                    .unwrap_or_else(|| HeaderValue::from_static("application/json"));
                let bytes = response.bytes().await?;
                let mut current = job.lock().await;
                if current.response.state != JobState::Running {
                    return Err(SupervisorError::Cancelled);
                }
                current.response.state = if status.is_success() {
                    JobState::Completed
                } else {
                    JobState::Failed
                };
                current.response.resource_reclaimed = true;
                drop(current);
                self.enqueue_worker(worker).await?;
                self.log_job_completed(&job, started.elapsed(), bytes.len())
                    .await;
                self.record_terminal(&job_id).await;
                Ok((status, response_type, bytes))
            }
            Err(error) => {
                let cancelled = {
                    let mut current = job.lock().await;
                    if matches!(
                        current.response.state,
                        JobState::Cancelling | JobState::Cancelled
                    ) {
                        true
                    } else {
                        current.response.state = JobState::Failed;
                        current.response.error = Some(error.to_string());
                        false
                    }
                };
                if cancelled {
                    return Err(SupervisorError::Cancelled);
                }
                self.retire_worker(&worker, "worker_failure").await;
                self.replenish_worker(worker.slot);
                self.log_job("asr.job_failed", "error", &job).await;
                self.record_terminal(&job_id).await;
                Err(SupervisorError::Http(error))
            }
        }
    }

    pub async fn cancel(
        self: &Arc<Self>,
        job_id: &str,
        reason: &'static str,
    ) -> Result<JobResponse, SupervisorError> {
        let job = self.job(job_id).await?;
        let mut queued_response = None;
        let worker = {
            let mut current = job.lock().await;
            if current.response.state.is_terminal() {
                return Ok(current.response.clone());
            }
            if current.response.state == JobState::Cancelling {
                None
            } else {
                current.cancel_requested_at = Some(Instant::now());
                if current.response.state == JobState::Queued {
                    current.response.state = JobState::Cancelled;
                    current.response.resource_reclaimed = true;
                    current.response.cancel_latency_ms = Some(0);
                    queued_response = Some(current.response.clone());
                    None
                } else {
                    current.response.state = JobState::Cancelling;
                    current.worker.clone()
                }
            }
        };
        if let Some(response) = queued_response {
            self.record_terminal(job_id).await;
            return Ok(response);
        }
        if let Some(worker) = worker {
            self.log_job("asr.cancel_accepted", "accepted", &job).await;
            let reclaimed = self.retire_worker(&worker, reason).await;
            let mut current = job.lock().await;
            let requested_at = current.cancel_requested_at.unwrap_or_else(Instant::now);
            current.response.state = JobState::Cancelled;
            current.response.resource_reclaimed = reclaimed;
            current.response.cancel_latency_ms = Some(
                requested_at
                    .elapsed()
                    .as_millis()
                    .try_into()
                    .unwrap_or(u64::MAX),
            );
            drop(current);
            self.log_job("asr.cancel_completed", "cancelled", &job)
                .await;
            self.record_terminal(job_id).await;
            self.replenish_worker(worker.slot);
        }
        self.wait_for_terminal(&job).await
    }

    pub async fn inspect(&self, job_id: &str) -> Result<JobResponse, SupervisorError> {
        let job = self.job(job_id).await?;
        let response = job.lock().await.response.clone();
        Ok(response)
    }

    pub async fn shutdown(&self) {
        let workers = self
            .workers
            .lock()
            .await
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for worker in workers {
            self.retire_worker(&worker, "supervisor_shutdown").await;
        }
    }

    async fn spawn_and_enqueue_worker(
        self: &Arc<Self>,
        slot: usize,
    ) -> Result<(), SupervisorError> {
        let generation = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        let port = self
            .config
            .worker_port_base
            .checked_add(
                u16::try_from(slot)
                    .map_err(|_| SupervisorError::Config("Whisper worker slot overflow".into()))?,
            )
            .ok_or_else(|| SupervisorError::Config("Whisper worker port overflow".into()))?;
        let endpoint = Url::parse(&format!("http://127.0.0.1:{port}/inference"))?;
        let mut child = Command::new(&self.config.worker_binary)
            .args([
                "--model-name",
                &self.config.model_name,
                "--device",
                &self.config.device,
                "--compute-type",
                &self.config.compute_type,
                "--language",
                &self.config.language,
                "--threads",
                &self.config.threads.to_string(),
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--beam-size",
                "1",
                "--best-of",
                "1",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()?;
        wait_until_ready(&self.client, &endpoint, &mut child).await?;
        let pid = child.id();
        let worker = Arc::new(Worker {
            slot,
            generation,
            endpoint,
            child: Mutex::new(child),
        });
        self.workers
            .lock()
            .await
            .insert(generation, Arc::clone(&worker));
        self.enqueue_worker(worker).await?;
        tracing::info!(
            service = SERVICE_NAME,
            component = "asr.supervisor",
            event = "asr.worker_started",
            outcome = "ok",
            worker_generation = generation,
            worker_slot = slot,
            worker_pid = pid,
            "Whisper worker ready"
        );
        Ok(())
    }

    async fn acquire_worker(&self) -> Result<Arc<Worker>, SupervisorError> {
        let worker = self
            .ready_receiver
            .lock()
            .await
            .recv()
            .await
            .ok_or(SupervisorError::WorkerPoolClosed)?;
        self.ready_count.fetch_sub(1, Ordering::AcqRel);
        Ok(worker)
    }

    async fn enqueue_worker(&self, worker: Arc<Worker>) -> Result<(), SupervisorError> {
        self.ready_sender
            .send(worker)
            .await
            .map_err(|_| SupervisorError::WorkerPoolClosed)?;
        self.ready_count.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    async fn retire_worker(&self, worker: &Worker, reason: &'static str) -> bool {
        self.workers.lock().await.remove(&worker.generation);
        let mut child = worker.child.lock().await;
        let pid = child.id();
        let _ = child.start_kill();
        let reclaimed = matches!(
            time::timeout(WORKER_EXIT_TIMEOUT, child.wait()).await,
            Ok(Ok(_))
        );
        tracing::info!(
            service = SERVICE_NAME,
            component = "asr.supervisor",
            event = "asr.worker_stopped",
            outcome = if reclaimed { "ok" } else { "error" },
            reason,
            worker_generation = worker.generation,
            worker_slot = worker.slot,
            worker_pid = pid,
            resource_reclaimed = reclaimed,
            "Whisper worker stopped"
        );
        reclaimed
    }

    fn replenish_worker(self: &Arc<Self>, slot: usize) {
        let supervisor = Arc::clone(self);
        tokio::spawn(async move {
            if let Err(error) = supervisor.spawn_and_enqueue_worker(slot).await {
                tracing::error!(
                    service = SERVICE_NAME,
                    component = "asr.supervisor",
                    event = "asr.worker_replacement_failed",
                    outcome = "error",
                    worker_slot = slot,
                    error = %error,
                    "Whisper replacement worker failed"
                );
            }
        });
    }

    async fn job(&self, job_id: &str) -> Result<Arc<Mutex<Job>>, SupervisorError> {
        self.jobs
            .lock()
            .await
            .get(job_id)
            .cloned()
            .ok_or_else(|| SupervisorError::JobNotFound(job_id.to_owned()))
    }

    async fn wait_for_terminal(&self, job: &Mutex<Job>) -> Result<JobResponse, SupervisorError> {
        time::timeout(TERMINAL_WAIT_TIMEOUT, async {
            loop {
                let response = job.lock().await.response.clone();
                if response.state.is_terminal() {
                    return response;
                }
                time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .map_err(|_| SupervisorError::CancellationTimeout)
    }

    async fn record_terminal(&self, job_id: &str) {
        let expired = {
            let mut terminal_jobs = self.terminal_jobs.lock().await;
            terminal_jobs.push_back(job_id.to_owned());
            if terminal_jobs.len() > self.config.terminal_job_limit {
                terminal_jobs.pop_front()
            } else {
                None
            }
        };
        if let Some(expired) = expired {
            self.jobs.lock().await.remove(&expired);
        }
    }

    async fn log_job(&self, event: &'static str, outcome: &'static str, job: &Mutex<Job>) {
        let current = job.lock().await;
        tracing::info!(
            service = SERVICE_NAME,
            component = "asr.supervisor",
            event,
            outcome,
            session_id = %current.response.session_id,
            turn_id = %current.response.turn_id,
            job_id = %current.response.job_id,
            state = ?current.response.state,
            worker_generation = current.response.worker_generation,
            resource_reclaimed = current.response.resource_reclaimed,
            cancel_latency_ms = current.response.cancel_latency_ms,
            "Whisper job lifecycle"
        );
    }

    async fn log_job_completed(&self, job: &Mutex<Job>, duration: Duration, output_bytes: usize) {
        let current = job.lock().await;
        tracing::info!(
            service = SERVICE_NAME,
            component = "asr.supervisor",
            event = "asr.job_completed",
            outcome = "ok",
            session_id = %current.response.session_id,
            turn_id = %current.response.turn_id,
            job_id = %current.response.job_id,
            worker_generation = current.response.worker_generation,
            duration_ms = duration.as_millis() as u64,
            output_bytes,
            "Whisper job completed"
        );
    }
}

async fn wait_until_ready(
    client: &Client,
    endpoint: &Url,
    child: &mut Child,
) -> Result<(), SupervisorError> {
    time::timeout(WORKER_START_TIMEOUT, async {
        loop {
            if let Some(status) = child.try_wait()? {
                return Err(SupervisorError::WorkerExited(status.to_string()));
            }
            if client
                .request(reqwest::Method::OPTIONS, endpoint.clone())
                .send()
                .await
                .is_ok_and(|response| response.status().is_success())
            {
                return Ok(());
            }
            time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .map_err(|_| SupervisorError::WorkerStartTimeout)?
}

#[derive(Debug, Error)]
pub enum SupervisorError {
    #[error("invalid Whisper supervisor configuration: {0}")]
    Config(String),
    #[error("Whisper job not found: {0}")]
    JobNotFound(String),
    #[error("Whisper job already exists: {0}")]
    DuplicateJob(String),
    #[error("Whisper job was cancelled")]
    Cancelled,
    #[error("Whisper job queue is full")]
    QueueFull,
    #[error("Whisper worker pool closed")]
    WorkerPoolClosed,
    #[error("Whisper worker did not start before its deadline")]
    WorkerStartTimeout,
    #[error("Whisper worker exited: {0}")]
    WorkerExited(String),
    #[error("Whisper cancellation acknowledgement timed out")]
    CancellationTimeout,
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Http(#[from] reqwest::Error),
    #[error(transparent)]
    Url(#[from] url::ParseError),
}

#[cfg(all(test, unix))]
mod tests;
