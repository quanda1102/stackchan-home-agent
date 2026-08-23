use std::path::{Path, PathBuf};
use std::time::Duration;

use tokio_util::sync::CancellationToken;

use crate::tools::error::{ToolError, ToolResult};

#[derive(Debug, Clone)]
pub struct ToolContext {
    workspace_root: PathBuf,
    pub command_timeout: Duration,
    pub max_output_bytes: usize,
    pub cancellation_token: CancellationToken,
}

impl ToolContext {
    pub fn new(
        workspace_root: impl Into<PathBuf>,
        cancellation_token: CancellationToken,
    ) -> ToolResult<Self> {
        let workspace_root = workspace_root.into().canonicalize()?;

        Ok(Self {
            workspace_root,
            command_timeout: Duration::from_secs(30),
            max_output_bytes: 1024 * 1024,
            cancellation_token,
        })
    }

    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    pub fn with_command_timeout(mut self, timeout: Duration) -> Self {
        self.command_timeout = timeout;
        self
    }

    pub fn with_max_output_bytes(mut self, limit: usize) -> Self {
        self.max_output_bytes = limit;
        self
    }

    /// Clones this policy with a turn-scoped cancellation token.
    #[must_use]
    pub fn with_cancellation_token(&self, cancellation_token: CancellationToken) -> Self {
        Self {
            workspace_root: self.workspace_root.clone(),
            command_timeout: self.command_timeout,
            max_output_bytes: self.max_output_bytes,
            cancellation_token,
        }
    }

    pub fn resolve_existing_path(&self, requested: impl AsRef<Path>) -> ToolResult<PathBuf> {
        let joined = self.workspace_root.join(requested);
        let canonical = joined.canonicalize().map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                ToolError::PathNotFound(joined.clone())
            } else {
                ToolError::Io(error)
            }
        })?;

        self.ensure_inside_workspace(&canonical)?;

        Ok(canonical)
    }

    pub fn resolve_writable_path(&self, requested: impl AsRef<Path>) -> ToolResult<PathBuf> {
        let joined = self.workspace_root.join(requested);

        // The file may not exist yet, so canonicalize its parent directory.
        let parent = joined
            .parent()
            .ok_or_else(|| ToolError::PathOutsideWorkspace(joined.clone()))?;

        let canonical_parent = parent.canonicalize().map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                ToolError::PathNotFound(parent.to_path_buf())
            } else {
                ToolError::Io(error)
            }
        })?;

        self.ensure_inside_workspace(&canonical_parent)?;

        let file_name = joined
            .file_name()
            .ok_or_else(|| ToolError::PathOutsideWorkspace(joined.clone()))?;

        Ok(canonical_parent.join(file_name))
    }

    fn ensure_inside_workspace(&self, path: &Path) -> ToolResult<()> {
        if !path.starts_with(&self.workspace_root) {
            return Err(ToolError::PathOutsideWorkspace(path.to_path_buf()));
        }

        Ok(())
    }
}
