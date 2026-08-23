use std::collections::HashMap;
use std::sync::Arc;

use crate::tools::Tool;
use crate::tools::definition::ToolDefinition;
use crate::tools::error::{ToolError, ToolResult};

#[derive(Default)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<T>(&mut self, tool: T) -> ToolResult<()>
    where
        T: Tool + 'static,
    {
        self.register_arc(Arc::new(tool))
    }

    pub fn register_arc(&mut self, tool: Arc<dyn Tool>) -> ToolResult<()> {
        let definition = tool.definition();
        let name = definition.name.as_str().to_owned();

        if self.tools.contains_key(&name) {
            return Err(ToolError::Execution(format!(
                "tool `{name}` is already registered"
            )));
        }

        self.tools.insert(name, tool);

        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    pub fn definitions(&self) -> Vec<ToolDefinition> {
        self.tools.values().map(|tool| tool.definition()).collect()
    }

    pub fn names(&self) -> Vec<String> {
        self.tools.keys().cloned().collect()
    }
}
