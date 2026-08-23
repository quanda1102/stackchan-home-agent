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

use thiserror::Error;
use tokio::{
    fs,
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::{Mutex, Semaphore, mpsc},
    time,
};
use uuid::Uuid;

use super::contract::{JobResponse, JobState, WorkerCommand, WorkerEvent};

const SERVICE_NAME: &str = "agentrs-piper";
const WORKER_EXIT_TIMEOUT: Duration = Duration::from_millis(200);
const TERMINAL_WAIT_TIMEOUT: Duration = Duration::from_secs(1);

#[derive(Debug, Clone)]
pub struct SupervisorConfig {
    pub worker_count: usize,
    pub worker_script: PathBuf,
    pub voices_dir: PathBuf,
    pub default_voice: String,
    pub output_dir: PathBuf,
    pub terminal_job_limit: usize,
    pub queue_capacity: usize,
}

impl SupervisorConfig {
    pub fn from_env() -> Result<Self, SupervisorError> {
        let worker_count = std::env::var("PIPER_WORKER_COUNT")
            .unwrap_or_else(|_| "2".into())
            .parse::<usize>()
            .map_err(|error| SupervisorError::Config(error.to_string()))?;
        if worker_count < 2 {
            return Err(SupervisorError::Config(
                "PIPER_WORKER_COUNT must be at least 2".into(),
            ));
        }
        let terminal_job_limit = std::env::var("PIPER_TERMINAL_JOB_LIMIT")
            .unwrap_or_else(|_| "1000".into())
            .parse::<usize>()
            .map_err(|error| SupervisorError::Config(error.to_string()))?;
        if terminal_job_limit == 0 {
            return Err(SupervisorError::Config(
                "PIPER_TERMINAL_JOB_LIMIT must be greater than zero".into(),
            ));
        }
        let queue_capacity = std::env::var("PIPER_QUEUE_CAPACITY")
            .unwrap_or_else(|_| "16".into())
            .parse::<usize>()
            .map_err(|error| SupervisorError::Config(error.to_string()))?;
        if queue_capacity < worker_count {
            return Err(SupervisorError::Config(
                "PIPER_QUEUE_CAPACITY must be at least PIPER_WORKER_COUNT".into(),
            ));
        }
        Ok(Self {
            worker_count,
            worker_script: std::env::var("PIPER_WORKER_SCRIPT")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("/app/piper_worker.py")),
            voices_dir: std::env::var("PIPER_VOICES_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("/voices")),
            default_voice: std::env::var("PIPER_DEFAULT_VOICE")
                .unwrap_or_else(|_| "en_US-lessac-medium".into()),
            output_dir: std::env::var("PIPER_OUTPUT_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("/tmp/agentrs-piper")),
            terminal_job_limit,
            queue_capacity,
        })
    }
}

struct Worker {
    generation: u64,
    child: Mutex<Child>,
    input: Mutex<ChildStdin>,
    output: Mutex<BufReader<ChildStdout>>,
}

struct Job {
    response: JobResponse,
    cancel_requested_at: Option<Instant>,
    worker: Option<Arc<Worker>>,
}

pub struct PiperSupervisor {
    config: SupervisorConfig,
    generation: AtomicU64,
    ready_count: AtomicUsize,
    ready_sender: mpsc::Sender<Arc<Worker>>,
    ready_receiver: Mutex<mpsc::Receiver<Arc<Worker>>>,
    workers: Mutex<HashMap<u64, Arc<Worker>>>,
    jobs: Mutex<HashMap<String, Arc<Mutex<Job>>>>,
    terminal_jobs: Mutex<VecDeque<String>>,
    job_slots: Arc<Semaphore>,
}

impl PiperSupervisor {
    pub async fn start(config: SupervisorConfig) -> Result<Arc<Self>, SupervisorError> {
        fs::create_dir_all(&config.output_dir).await?;
        let (ready_sender, ready_receiver) = mpsc::channel(config.worker_count);
        let job_slots = Arc::new(Semaphore::new(config.queue_capacity));
        let supervisor = Arc::new(Self {
            config,
            generation: AtomicU64::new(0),
            ready_count: AtomicUsize::new(0),
            ready_sender,
            ready_receiver: Mutex::new(ready_receiver),
            workers: Mutex::new(HashMap::new()),
            jobs: Mutex::new(HashMap::new()),
            terminal_jobs: Mutex::new(VecDeque::new()),
            job_slots,
        });
        for _ in 0..supervisor.config.worker_count {
            supervisor.spawn_and_enqueue_worker().await?;
        }
        tracing::info!(
            service = SERVICE_NAME,
            component = "tts.supervisor",
            event = "tts.supervisor_ready",
            outcome = "ok",
            ready_workers = supervisor.ready_count(),
            "Piper supervisor ready"
        );
        Ok(supervisor)
    }

    pub fn ready_count(&self) -> usize {
        self.ready_count.load(Ordering::Acquire)
    }

    pub fn worker_count(&self) -> usize {
        self.config.worker_count
    }

    pub async fn synthesize(
        self: &Arc<Self>,
        job_id: String,
        session_id: String,
        turn_id: String,
        text: String,
        voice: Option<String>,
    ) -> Result<Vec<u8>, SupervisorError> {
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
        self.log_job("tts.job_queued", "queued", &job).await;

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
        self.log_job("tts.job_started", "started", &job).await;

        let output_path = self
            .config
            .output_dir
            .join(format!("{}.wav", Uuid::new_v4()));
        let result = self
            .run_worker(&worker, &text, voice.as_deref(), &output_path)
            .await;
        let _ = fs::remove_file(&output_path).await;
        match result {
            Ok(audio) => {
                let mut current = job.lock().await;
                if current.response.state != JobState::Running {
                    return Err(SupervisorError::Cancelled);
                }
                current.response.state = JobState::Completed;
                current.response.resource_reclaimed = true;
                drop(current);
                self.enqueue_worker(worker).await?;
                self.log_job_completed(&job, started.elapsed(), audio.len())
                    .await;
                self.record_terminal(&job_id).await;
                Ok(audio)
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
                self.replenish_worker();
                self.log_job("tts.job_failed", "error", &job).await;
                self.record_terminal(&job_id).await;
                Err(error)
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
            self.log_job("tts.cancel_completed", "cancelled", &job)
                .await;
            self.record_terminal(job_id).await;
            return Ok(response);
        }
        if let Some(worker) = worker {
            self.log_job("tts.cancel_accepted", "accepted", &job).await;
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
            self.log_job("tts.cancel_completed", "cancelled", &job)
                .await;
            self.record_terminal(job_id).await;
            self.replenish_worker();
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

    async fn spawn_and_enqueue_worker(self: &Arc<Self>) -> Result<(), SupervisorError> {
        let generation = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        let mut child = Command::new("python3")
            .arg(&self.config.worker_script)
            .env("PIPER_VOICES_DIR", &self.config.voices_dir)
            .env("PIPER_DEFAULT_VOICE", &self.config.default_voice)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()?;
        let input = child
            .stdin
            .take()
            .ok_or(SupervisorError::MissingWorkerPipe)?;
        let output = child
            .stdout
            .take()
            .ok_or(SupervisorError::MissingWorkerPipe)?;
        let mut output = BufReader::new(output);
        let event = read_worker_event(&mut output).await?;
        if event.event != "ready" {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(SupervisorError::WorkerProtocol(
                event
                    .error
                    .unwrap_or_else(|| "worker did not become ready".into()),
            ));
        }
        let pid = child.id();
        let worker = Arc::new(Worker {
            generation,
            child: Mutex::new(child),
            input: Mutex::new(input),
            output: Mutex::new(output),
        });
        self.workers
            .lock()
            .await
            .insert(generation, Arc::clone(&worker));
        self.enqueue_worker(worker).await?;
        tracing::info!(
            service = SERVICE_NAME,
            component = "tts.supervisor",
            event = "tts.worker_started",
            outcome = "ok",
            worker_generation = generation,
            worker_pid = pid,
            "Piper worker ready"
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

    async fn run_worker(
        &self,
        worker: &Worker,
        text: &str,
        voice: Option<&str>,
        output_path: &std::path::Path,
    ) -> Result<Vec<u8>, SupervisorError> {
        let output_path_text = output_path
            .to_str()
            .ok_or_else(|| SupervisorError::WorkerProtocol("non-UTF-8 output path".into()))?;
        let command = WorkerCommand {
            command: "synthesize",
            text,
            voice: voice.unwrap_or(&self.config.default_voice),
            output_path: output_path_text,
        };
        let mut serialized = serde_json::to_vec(&command)?;
        serialized.push(b'\n');
        worker.input.lock().await.write_all(&serialized).await?;
        let mut output = worker.output.lock().await;
        let event = read_worker_event(&mut output).await?;
        if event.event != "completed" || event.output_path.as_deref() != Some(output_path_text) {
            return Err(SupervisorError::WorkerProtocol(
                event
                    .error
                    .unwrap_or_else(|| "invalid completion event".into()),
            ));
        }
        fs::read(output_path).await.map_err(SupervisorError::Io)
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
            component = "tts.supervisor",
            event = "tts.worker_stopped",
            outcome = if reclaimed { "ok" } else { "error" },
            reason,
            worker_generation = worker.generation,
            worker_pid = pid,
            resource_reclaimed = reclaimed,
            "Piper worker stopped"
        );
        reclaimed
    }

    fn replenish_worker(self: &Arc<Self>) {
        let supervisor = Arc::clone(self);
        tokio::spawn(async move {
            if let Err(error) = supervisor.spawn_and_enqueue_worker().await {
                tracing::error!(
                    service = SERVICE_NAME,
                    component = "tts.supervisor",
                    event = "tts.worker_replacement_failed",
                    outcome = "error",
                    error = %error,
                    "Piper replacement worker failed"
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
            component = "tts.supervisor",
            event,
            outcome,
            session_id = %current.response.session_id,
            turn_id = %current.response.turn_id,
            job_id = %current.response.job_id,
            state = ?current.response.state,
            worker_generation = current.response.worker_generation,
            resource_reclaimed = current.response.resource_reclaimed,
            cancel_latency_ms = current.response.cancel_latency_ms,
            "Piper job lifecycle"
        );
    }

    async fn log_job_completed(&self, job: &Mutex<Job>, duration: Duration, output_bytes: usize) {
        let current = job.lock().await;
        tracing::info!(
            service = SERVICE_NAME,
            component = "tts.supervisor",
            event = "tts.job_completed",
            outcome = "ok",
            session_id = %current.response.session_id,
            turn_id = %current.response.turn_id,
            job_id = %current.response.job_id,
            worker_generation = current.response.worker_generation,
            duration_ms = duration.as_millis() as u64,
            output_bytes,
            "Piper job completed"
        );
    }
}

async fn read_worker_event(
    output: &mut BufReader<ChildStdout>,
) -> Result<WorkerEvent, SupervisorError> {
    let mut line = String::new();
    if output.read_line(&mut line).await? == 0 {
        return Err(SupervisorError::WorkerExited);
    }
    serde_json::from_str(&line).map_err(SupervisorError::Json)
}

#[derive(Debug, Error)]
pub enum SupervisorError {
    #[error("invalid Piper supervisor configuration: {0}")]
    Config(String),
    #[error("Piper job not found: {0}")]
    JobNotFound(String),
    #[error("Piper job already exists: {0}")]
    DuplicateJob(String),
    #[error("Piper job was cancelled")]
    Cancelled,
    #[error("Piper cancellation acknowledgement timed out")]
    CancellationTimeout,
    #[error("Piper worker pool closed")]
    WorkerPoolClosed,
    #[error("Piper job queue is full")]
    QueueFull,
    #[error("Piper worker pipe was unavailable")]
    MissingWorkerPipe,
    #[error("Piper worker exited before completing its command")]
    WorkerExited,
    #[error("Piper worker protocol failed: {0}")]
    WorkerProtocol(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cancellation_kills_worker_and_replenishes_pool() {
        let root = std::env::temp_dir().join(format!("agentrs-piper-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&root).await.expect("create test root");
        let worker_script = root.join("worker.py");
        fs::write(
            &worker_script,
            r#"import json, sys, time
print('{"event":"ready"}', flush=True)
for line in sys.stdin:
    json.loads(line)
    time.sleep(60)
"#,
        )
        .await
        .expect("write fake worker");
        let supervisor = PiperSupervisor::start(SupervisorConfig {
            worker_count: 2,
            worker_script,
            voices_dir: root.clone(),
            default_voice: "test".into(),
            output_dir: root.join("output"),
            terminal_job_limit: 4,
            queue_capacity: 2,
        })
        .await
        .expect("start supervisor");
        let running_supervisor = Arc::clone(&supervisor);
        let synthesis = tokio::spawn(async move {
            running_supervisor
                .synthesize(
                    "tts:turn:1".into(),
                    "session".into(),
                    "turn".into(),
                    "slow synthesis".into(),
                    None,
                )
                .await
        });
        time::timeout(Duration::from_secs(1), async {
            loop {
                if supervisor
                    .inspect("tts:turn:1")
                    .await
                    .is_ok_and(|job| job.state == JobState::Running)
                {
                    break;
                }
                time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("job entered running state");
        let second_supervisor = Arc::clone(&supervisor);
        let second_synthesis = tokio::spawn(async move {
            second_supervisor
                .synthesize(
                    "tts:turn:2".into(),
                    "session".into(),
                    "turn".into(),
                    "second slow synthesis".into(),
                    None,
                )
                .await
        });
        time::timeout(Duration::from_secs(1), async {
            loop {
                if supervisor
                    .inspect("tts:turn:2")
                    .await
                    .is_ok_and(|job| job.state == JobState::Running)
                {
                    break;
                }
                time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("second job entered running state");
        let overflow = supervisor
            .synthesize(
                "tts:turn:overflow".into(),
                "session".into(),
                "turn".into(),
                "rejected synthesis".into(),
                None,
            )
            .await;
        assert!(matches!(overflow, Err(SupervisorError::QueueFull)));

        let cancelled = supervisor
            .cancel("tts:turn:1", "test")
            .await
            .expect("cancel job");
        assert_eq!(cancelled.state, JobState::Cancelled);
        assert!(cancelled.resource_reclaimed);
        assert!(cancelled.cancel_latency_ms.is_some_and(|value| value < 250));
        assert!(matches!(
            synthesis.await.expect("join synthesis"),
            Err(SupervisorError::Cancelled)
        ));
        let second_cancelled = supervisor
            .cancel("tts:turn:2", "test")
            .await
            .expect("cancel second job");
        assert!(second_cancelled.resource_reclaimed);
        assert!(matches!(
            second_synthesis.await.expect("join second synthesis"),
            Err(SupervisorError::Cancelled)
        ));
        time::timeout(Duration::from_secs(1), async {
            while supervisor.ready_count() != 2 {
                time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("warm pool replenished");

        supervisor.shutdown().await;
        fs::remove_dir_all(root).await.expect("remove test root");
    }
}
