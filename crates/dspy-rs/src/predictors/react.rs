use anyhow::Result;
use rig::tool::ToolDyn;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use tracing::debug;

use crate::core::Module;
use crate::{
    Chat, Example, GLOBAL_SETTINGS, LmUsage, Prediction,
};

/// ReAct (Reasoning + Acting) agent module.
///
/// Mirrors Python DSPy's `dspy.ReAct`. Implements the ReAct pattern where the
/// LM reasons about what to do, takes an action (tool call), observes the result,
/// and repeats until it has enough information to produce the final answer.
///
/// # Algorithm
/// 1. Think: Generate reasoning about what to do next
/// 2. Act: Call a tool based on the reasoning
/// 3. Observe: Get the tool result
/// 4. Repeat until the LM decides to produce the final answer or max_iters is reached
pub struct ReAct {
    tools: Vec<Arc<dyn ToolDyn>>,
    max_iters: usize,
    instruction: String,
}

impl ReAct {
    pub fn new(instruction: impl Into<String>, tools: Vec<Arc<dyn ToolDyn>>) -> Self {
        Self {
            tools,
            max_iters: 5,
            instruction: instruction.into(),
        }
    }

    pub fn with_max_iters(mut self, max: usize) -> Self {
        self.max_iters = max;
        self
    }

    /// Execute the ReAct loop. Returns a Prediction containing the final answer
    /// and the full trajectory of thought/action/observation steps.
    #[tracing::instrument(
        name = "dsrs.react.forward",
        level = "debug",
        skip(self, inputs),
        fields(
            tool_count = self.tools.len(),
            max_iters = self.max_iters
        )
    )]
    pub async fn forward(&self, inputs: Example) -> Result<Prediction> {
        let lm = {
            let guard = GLOBAL_SETTINGS.read().unwrap();
            let settings = guard.as_ref().unwrap();
            Arc::clone(&settings.lm)
        };

        let mut trajectory: Vec<HashMap<String, String>> = Vec::new();
        let mut total_usage = LmUsage::default();

        // Build initial system message
        let tool_descriptions = self.format_tool_descriptions();
        let system_message = format!(
            "{}\n\nYou have access to the following tools:\n{}\n\n\
             Use the ReAct pattern: Think about what to do, then take an action using a tool, \
             then observe the result. Repeat until you can provide the final answer.\n\n\
             When you are ready to give the final answer, respond with:\n\
             [[ ## answer ## ]]\nYour final answer here\n[[ ## completed ## ]]",
            self.instruction, tool_descriptions
        );

        let mut chat = Chat::new(vec![]);
        chat.push("system", &system_message);

        // Format input fields
        let mut input_text = String::new();
        for key in &inputs.input_keys {
            if let Some(value) = inputs.data.get(key) {
                let value_str = if let Some(s) = value.as_str() {
                    s.to_string()
                } else {
                    value.to_string()
                };
                input_text.push_str(&format!("[[ ## {} ## ]]\n{}\n\n", key, value_str));
            }
        }
        chat.push("user", &input_text);

        for iter in 0..self.max_iters {
            debug!(iteration = iter, "react iteration");

            let response = lm.call(chat.clone(), self.tools.clone()).await?;
            total_usage.prompt_tokens += response.usage.prompt_tokens;
            total_usage.completion_tokens += response.usage.completion_tokens;
            total_usage.total_tokens += response.usage.total_tokens;

            let content = response.output.content();

            // Check if this is the final answer
            if content.contains("[[ ## answer ## ]]") || content.contains("[[ ## completed ## ]]") {
                debug!(iteration = iter, "react found final answer");
                let mut output = parse_react_output(&content);
                output.insert(
                    "trajectory".to_string(),
                    serde_json::to_value(&trajectory)?,
                );
                output.insert(
                    "iterations".to_string(),
                    serde_json::json!(iter + 1),
                );
                return Ok(Prediction::new(output, total_usage));
            }

            // Check for tool calls
            if !response.tool_calls.is_empty() {
                for (i, tool_call) in response.tool_calls.iter().enumerate() {
                    let mut step = HashMap::new();
                    step.insert("thought".to_string(), content.clone());
                    step.insert("action".to_string(), format!("{:?}", tool_call));

                    if i < response.tool_executions.len() {
                        step.insert(
                            "observation".to_string(),
                            response.tool_executions[i].clone(),
                        );
                    }
                    trajectory.push(step);
                }

                // Add the tool results to the chat
                chat.push("assistant", &content);
                let observations = response.tool_executions.join("\n");
                chat.push(
                    "user",
                    &format!("Observation:\n{}\n\nContinue reasoning or provide the final answer.", observations),
                );
            } else {
                // No tool calls - add the reasoning and ask to continue
                let mut step = HashMap::new();
                step.insert("thought".to_string(), content.clone());
                trajectory.push(step);

                chat.push("assistant", &content);
                chat.push(
                    "user",
                    "Please continue. If you have the answer, respond with [[ ## answer ## ]] followed by your answer and [[ ## completed ## ]].",
                );
            }
        }

        // Max iterations reached - return whatever we have
        debug!(
            max_iters = self.max_iters,
            "react max iterations reached"
        );

        let mut output = HashMap::new();
        output.insert(
            "answer".to_string(),
            serde_json::json!("Max iterations reached without a final answer."),
        );
        output.insert(
            "trajectory".to_string(),
            serde_json::to_value(&trajectory)?,
        );
        output.insert(
            "iterations".to_string(),
            serde_json::json!(self.max_iters),
        );

        Ok(Prediction::new(output, total_usage))
    }

    fn format_tool_descriptions(&self) -> String {
        if self.tools.is_empty() {
            return "No tools available.".to_string();
        }
        // Tools are trait objects, so we can't easily get descriptions.
        // Return a placeholder noting the number of tools.
        format!("{} tool(s) available for use.", self.tools.len())
    }
}

impl Module for ReAct {
    async fn forward(&self, inputs: Example) -> Result<Prediction> {
        ReAct::forward(self, inputs).await
    }
}

/// Parse the final output from a ReAct response.
fn parse_react_output(content: &str) -> HashMap<String, Value> {
    let mut output = HashMap::new();

    // Try to extract fields using the [[ ## field ## ]] protocol
    let mut current_field: Option<String> = None;
    let mut current_value = String::new();

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("[[ ## ") && trimmed.ends_with(" ## ]]") {
            // Save previous field
            if let Some(field) = current_field.take() {
                if field != "completed" {
                    output.insert(
                        field,
                        serde_json::json!(current_value.trim()),
                    );
                }
            }
            let field_name = trimmed
                .strip_prefix("[[ ## ")
                .unwrap()
                .strip_suffix(" ## ]]")
                .unwrap()
                .to_string();
            current_field = Some(field_name);
            current_value.clear();
        } else if current_field.is_some() {
            if !current_value.is_empty() {
                current_value.push('\n');
            }
            current_value.push_str(line);
        }
    }

    // Save last field
    if let Some(field) = current_field {
        if field != "completed" {
            output.insert(field, serde_json::json!(current_value.trim()));
        }
    }

    // If no structured output found, treat entire content as the answer
    if output.is_empty() {
        output.insert("answer".to_string(), serde_json::json!(content.trim()));
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_react_output_structured() {
        let content = "[[ ## answer ## ]]\nParis\n\n[[ ## completed ## ]]";
        let output = parse_react_output(content);
        assert_eq!(output.get("answer").unwrap(), "Paris");
    }

    #[test]
    fn test_parse_react_output_unstructured() {
        let content = "The answer is Paris.";
        let output = parse_react_output(content);
        assert_eq!(output.get("answer").unwrap(), "The answer is Paris.");
    }

    #[test]
    fn test_parse_react_output_multiple_fields() {
        let content = "[[ ## reasoning ## ]]\nI looked it up.\n\n[[ ## answer ## ]]\nParis\n\n[[ ## completed ## ]]";
        let output = parse_react_output(content);
        assert_eq!(output.get("reasoning").unwrap(), "I looked it up.");
        assert_eq!(output.get("answer").unwrap(), "Paris");
    }
}
