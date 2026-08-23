use async_trait::async_trait;
use serde_json::Value;

pub mod builtin {
    pub mod read_file;
    pub mod run_command;
    pub mod write_file;
}

pub mod context;
#[path = "defination.rs"]
pub mod definition;
pub mod error;
pub mod output;
pub mod registry;
pub mod router;

pub use context::ToolContext;
use definition::ToolDefinition;
use error::ToolResult;
use output::ToolOutput;

#[async_trait]
pub trait Tool: Send + Sync {
    fn definition(&self) -> ToolDefinition;

    async fn execute(&self, context: &ToolContext, arguments: Value) -> ToolResult<ToolOutput>;
}

pub use builtin::read_file::ReadFileTool;
pub use builtin::run_command::RunCommandTool;
pub use builtin::write_file::WriteFileTool;
pub use registry::ToolRegistry;
pub use router::ToolRouter;

#[cfg(test)]
mod tests {
    use super::{ReadFileTool, RunCommandTool, ToolRegistry, WriteFileTool};

    #[test]
    fn registers_builtin_tools() {
        let mut registry = ToolRegistry::new();
        registry.register(ReadFileTool).unwrap();
        registry.register(WriteFileTool).unwrap();
        registry.register(RunCommandTool).unwrap();

        let names = registry.names();
        assert!(names.contains(&"read_file".to_owned()));
        assert!(names.contains(&"write_file".to_owned()));
        assert!(names.contains(&"run_command".to_owned()));
    }
}
