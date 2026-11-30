use std::{fmt::Write as _, iter, mem};

use serde_json::{Value, json};

use crate::{
    error::{Error, Result},
    processor::{chat::ChatTemplate, text::TextTokenizer},
    structured::grammar::{json_schema, lark_string},
};

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const FUNCTION: &str = "<function=";
const PARAMETER: &str = "<parameter=";
const PARAMETER_CLOSE: &str = "</parameter>";
const PARAMETER_END: &str = "\n</parameter>\n";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tool {
    pub name: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    Required,
    Function(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolFormat {
    JsonTags,
    XmlTags,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolSyntax {
    pub format: ToolFormat,
    pub open: i64,
    pub close: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolOutput {
    Text(String),
    Call(ToolCall),
}

#[derive(Debug, Clone)]
pub struct ToolCallParser {
    format: ToolFormat,
    tools: Vec<Tool>,
    buffer: String,
    inside: bool,
}

impl Tool {
    pub fn parse(tool: &Value) -> Result<Self> {
        if tool["type"] != "function" {
            return Err(Error::invalid("a tool whose type is not `function`"));
        }

        let function = &tool["function"];
        let name = function["name"]
            .as_str()
            .filter(|name| !name.is_empty())
            .ok_or_else(|| Error::invalid("a tool without a name"))?;
        let parameters = match &function["parameters"] {
            Value::Null => json!({"type": "object", "properties": {}}),
            parameters @ Value::Object(_) => parameters.clone(),
            _ => {
                return Err(Error::invalid(format!(
                    "tool `{name}`'s parameters, which are not a JSON schema object"
                )));
            }
        };
        Ok(Self {
            name: name.to_owned(),
            parameters,
        })
    }

    fn property_type(&self, name: &str) -> Option<&str> {
        self.parameters["properties"][name]["type"].as_str()
    }
}

impl ToolSyntax {
    pub fn find(template: &ChatTemplate, tokenizer: &TextTokenizer) -> Option<Self> {
        let source = template.source();
        if !source.contains(OPEN) {
            return None;
        }

        let format = if source.contains(FUNCTION) {
            ToolFormat::XmlTags
        } else {
            ToolFormat::JsonTags
        };
        Some(Self {
            format,
            open: tokenizer.token_id(OPEN).ok()?,
            close: tokenizer.token_id(CLOSE).ok()?,
        })
    }

    pub fn grammar(
        &self,
        tools: &[Tool],
        choice: &ToolChoice,
        parallel: bool,
        stop_tokens: &[i64],
    ) -> Result<String> {
        let chosen = tools
            .iter()
            .enumerate()
            .filter(|(_, tool)| match choice {
                ToolChoice::Function(name) => tool.name == *name,
                ToolChoice::Auto | ToolChoice::Required => true,
            })
            .collect::<Vec<_>>();
        if chosen.is_empty() {
            return Err(Error::invalid("a tool choice that names no given tool"));
        }

        let mut grammar = String::new();
        let calls = if parallel && !matches!(choice, ToolChoice::Function(_)) {
            "call (\"\\n\" call)*"
        } else {
            "call"
        };
        match choice {
            ToolChoice::Auto => {
                let excluded = iter::once(&self.open)
                    .chain(stop_tokens)
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                let _ = writeln!(grammar, "start: text ({calls})?");
                let _ = writeln!(grammar, "text: <[^{excluded}]>*");
            }
            ToolChoice::Required | ToolChoice::Function(_) => {
                let _ = writeln!(grammar, "start: {calls}");
            }
        }

        let alternatives = chosen
            .iter()
            .map(|(index, _)| format!("call_{index}"))
            .collect::<Vec<_>>()
            .join(" | ");
        let _ = writeln!(grammar, "call: {alternatives}");
        for (index, tool) in chosen {
            match self.format {
                ToolFormat::JsonTags => self.json_rules(&mut grammar, index, tool)?,
                ToolFormat::XmlTags => self.xml_rules(&mut grammar, index, tool)?,
            }
        }
        Ok(grammar)
    }

    fn json_rules(&self, grammar: &mut String, index: usize, tool: &Tool) -> Result<()> {
        let name = serde_json::to_string(&tool.name).map_err(Error::json_value("tool name"))?;
        let _ = writeln!(
            grammar,
            "call_{index}: <[{}]> {} args_{index} {} <[{}]>",
            self.open,
            lark_string(&format!("\n{{\"name\": {name}, \"arguments\": "))?,
            lark_string("}\n")?,
            self.close,
        );
        let _ = writeln!(
            grammar,
            "args_{index}: %json {}",
            json_schema(&tool.parameters)
        );
        Ok(())
    }

    fn xml_rules(&self, grammar: &mut String, index: usize, tool: &Tool) -> Result<()> {
        let empty = serde_json::Map::new();
        let properties = tool.parameters["properties"].as_object().unwrap_or(&empty);
        let required = tool.parameters["required"]
            .as_array()
            .map_or_else(Vec::new, |required| {
                required
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
            });
        let parameters = properties
            .keys()
            .enumerate()
            .map(|(position, name)| {
                let optional = if required.contains(&name.as_str()) {
                    ""
                } else {
                    "?"
                };
                format!("param_{index}_{position}{optional}")
            })
            .collect::<Vec<_>>();
        let parameters = if parameters.is_empty() {
            "\"\"".to_owned()
        } else {
            parameters.join(" ")
        };
        let _ = writeln!(
            grammar,
            "call_{index}: <[{}]> {} params_{index} {} <[{}]>",
            self.open,
            lark_string(&format!("\n<function={}>\n", tool.name))?,
            lark_string("</function>\n")?,
            self.close,
        );
        let _ = writeln!(grammar, "params_{index}: {parameters}");
        for (position, (name, schema)) in properties.iter().enumerate() {
            let rule = format!("{index}_{position}");
            let _ = writeln!(
                grammar,
                "param_{rule}: {} value_{rule}",
                lark_string(&format!("<parameter={name}>\n"))?
            );
            if let Some(choices) = string_choices(schema) {
                let choices = choices
                    .iter()
                    .map(|choice| lark_string(choice))
                    .collect::<Result<Vec<_>>>()?
                    .join(" | ");
                let _ = writeln!(
                    grammar,
                    "value_{rule}: ({choices}) {}",
                    lark_string(PARAMETER_END)?
                );
            } else if schema["type"] == "string" {
                let _ = writeln!(
                    grammar,
                    "value_{rule}[lazy]: /(.|\\n)*\\n<\\/parameter>\\n/"
                );
            } else {
                let _ = writeln!(
                    grammar,
                    "value_{rule}: json_{rule} {}",
                    lark_string(PARAMETER_END)?
                );
                let _ = writeln!(grammar, "json_{rule}: %json {}", json_schema(schema));
            }
        }
        Ok(())
    }
}

impl ToolCallParser {
    #[must_use]
    pub const fn new(format: ToolFormat, tools: Vec<Tool>) -> Self {
        Self {
            format,
            tools,
            buffer: String::new(),
            inside: false,
        }
    }

    pub fn push(&mut self, text: &str) -> Vec<ToolOutput> {
        self.buffer.push_str(text);
        let mut outputs = Vec::new();
        loop {
            if self.inside {
                let Some(end) = self.buffer.find(CLOSE) else {
                    break;
                };
                let body = self.buffer[..end].to_owned();
                self.buffer.drain(..end + CLOSE.len());
                self.inside = false;
                outputs.push(self.call_or_text(&body, true));
            } else if let Some(start) = self.buffer.find(OPEN) {
                if start > 0 {
                    outputs.push(ToolOutput::Text(self.buffer[..start].to_owned()));
                }

                self.buffer.drain(..start + OPEN.len());
                self.inside = true;
            } else {
                let held = (1..OPEN.len())
                    .rev()
                    .find(|&length| self.buffer.ends_with(&OPEN[..length]))
                    .unwrap_or(0);
                let given = self.buffer.len() - held;
                if given > 0 {
                    outputs.push(ToolOutput::Text(self.buffer[..given].to_owned()));
                    self.buffer.drain(..given);
                }

                break;
            }
        }
        outputs
    }

    pub fn finish(&mut self) -> Vec<ToolOutput> {
        let rest = mem::take(&mut self.buffer);
        if self.inside {
            self.inside = false;
            return vec![self.call_or_text(&rest, false)];
        }
        if rest.is_empty() {
            Vec::new()
        } else {
            vec![ToolOutput::Text(rest)]
        }
    }

    fn call_or_text(&self, body: &str, closed: bool) -> ToolOutput {
        let call = match self.format {
            ToolFormat::JsonTags => json_call(body),
            ToolFormat::XmlTags => self.xml_call(body),
        };
        call.map_or_else(
            || {
                let close = if closed { CLOSE } else { "" };
                ToolOutput::Text(format!("{OPEN}{body}{close}"))
            },
            ToolOutput::Call,
        )
    }

    fn xml_call(&self, body: &str) -> Option<ToolCall> {
        let rest = body.trim().strip_prefix(FUNCTION)?;
        let (name, mut rest) = rest.split_once('>')?;
        let tool = self.tools.iter().find(|tool| tool.name == name);
        let mut arguments = serde_json::Map::new();
        while let Some(start) = rest.find(PARAMETER) {
            let (parameter, after) = rest[start + PARAMETER.len()..].split_once('>')?;
            let end = after.find(PARAMETER_CLOSE)?;
            let text = after[..end].strip_prefix('\n').unwrap_or(&after[..end]);
            let text = text.strip_suffix('\n').unwrap_or(text);
            let value = match tool.and_then(|tool| tool.property_type(parameter)) {
                Some("string") => Value::String(text.to_owned()),
                _ => serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_owned())),
            };
            arguments.insert(parameter.to_owned(), value);
            rest = &after[end + PARAMETER_CLOSE.len()..];
        }
        Some(ToolCall {
            name: name.to_owned(),
            arguments: Value::Object(arguments),
        })
    }
}

fn json_call(body: &str) -> Option<ToolCall> {
    let call: Value = serde_json::from_str(body.trim()).ok()?;
    let name = call["name"].as_str()?.to_owned();
    let arguments = match call.get("arguments").or_else(|| call.get("parameters")) {
        Some(Value::String(text)) => serde_json::from_str(text).ok()?,
        Some(arguments) => arguments.clone(),
        None => json!({}),
    };
    Some(ToolCall { name, arguments })
}

fn string_choices(schema: &Value) -> Option<Vec<&str>> {
    let values = match (&schema["enum"], &schema["const"]) {
        (Value::Array(values), _) => values.iter().collect::<Vec<_>>(),
        (_, value @ Value::String(_)) => vec![value],
        _ => return None,
    };
    values
        .into_iter()
        .map(Value::as_str)
        .collect::<Option<Vec<_>>>()
        .filter(|choices| !choices.is_empty())
}
