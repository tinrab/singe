use std::{borrow::Cow, cmp::Reverse, fmt::Write as _, mem};

use serde_json::{Deserializer, Map, Value, json};

use crate::{
    error::{Error, Result},
    processor::{
        chat::{ChatTemplate, Content, Message},
        text::TextTokenizer,
    },
    structured::grammar::{is_markup, json_schema, lark_string},
};

const FUNCTION: &str = "<function=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAMETER: &str = "<parameter=";
const PARAMETER_CLOSE: &str = "</parameter>";
const PARAMETER_END: &str = "\n</parameter>\n";
const VALUE_END: &str = "\n</parameter>";
const PYTHON_TAG: &str = "<|python_tag|>";

const USER: &str = "U_USER_MSG Hello END_U";
const ANSWER: &str = "A_ASSISTANT_MSG I can help END_A";
const FIRST: &str = "FUN_FIRST";
const SECOND: &str = "FUN_SECOND";
const ARGUMENT: &str = "ARG_FIRST";
const VALUE: &str = "VALUE_FIRST";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tool {
    pub name: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    Required,
    Function(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CallBody {
    Json {
        head: String,
        middle: String,
        tail: String,
    },
    Xml,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSyntax {
    body: CallBody,
    calls_open: String,
    call_open: String,
    call_close: String,
    separator: String,
    calls_close: String,
    parallel: bool,
    string_arguments: bool,
    optional_open: String,
    tags: Vec<(String, i64)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolOutput {
    Text(String),
    CallStart(String),
    Arguments(String),
}

#[derive(Debug, Clone)]
pub struct ToolCallParser {
    syntax: ToolSyntax,
    tools: Vec<Tool>,
    buffer: String,
    state: State,
    held: String,
    called: bool,
    plain: bool,
}

#[derive(Debug, Clone)]
enum State {
    Text,
    Between,
    Call(Call),
}

#[derive(Debug, Clone)]
struct Call {
    raw: String,
    name: Option<String>,
    parameters: usize,
    phase: Phase,
}

#[derive(Debug, Clone)]
enum Phase {
    Head,
    Name,
    Middle(String),
    Arguments(JsonScan),
    Function,
    Parameters,
    StringValue,
    OtherValue,
    Tail(String),
}

#[derive(Debug, Clone, Default)]
struct JsonScan {
    quoted: Option<bool>,
    string: bool,
    escaped: bool,
    depth: usize,
    text: String,
}

enum Step {
    Progress,
    Wait,
    Done,
    Fail,
}

enum Expect {
    Matched(String),
    Mismatch,
    Short,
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
        let added = tokenizer.added_tokens();
        [false, true].into_iter().find_map(|string_arguments| {
            [Content::Empty, Content::Text(String::new())]
                .iter()
                .find_map(|content| read(template, &added, content, string_arguments))
        })
    }

    #[must_use]
    pub fn template_messages<'a>(&self, messages: &'a [Message]) -> Cow<'a, [Message]> {
        if !self.string_arguments {
            return Cow::Borrowed(messages);
        }

        let mut messages = messages.to_vec();
        for call in messages
            .iter_mut()
            .flat_map(|message| &mut message.tool_calls)
        {
            let arguments = &mut call["function"]["arguments"];
            if !arguments.is_string() {
                *arguments = Value::String(arguments.to_string());
            }
        }
        Cow::Owned(messages)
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
        let excluded = |tags: &[i64]| {
            tags.iter()
                .chain(stop_tokens)
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(",")
        };
        match choice {
            ToolChoice::Auto => match self.opening_tag() {
                Some(tag) => {
                    let _ = writeln!(grammar, "start: text calls?");
                    let _ = writeln!(grammar, "text: <[^{}]>*", excluded(&[tag]));
                }
                None if self.opening().trim().is_empty() => {
                    let _ = writeln!(grammar, "start: calls | text");
                    let _ = writeln!(grammar, "text: /(\\s*[^\\s{{][\\s\\S]*)?/");
                }
                None => {
                    let _ = writeln!(grammar, "start: text calls?");
                    let _ = writeln!(grammar, "text: <[^{}]>*", excluded(&[]));
                }
            },
            ToolChoice::Required | ToolChoice::Function(_) => {
                let _ = writeln!(grammar, "start: calls");
            }
        }

        let repeated = if parallel && self.parallel && !matches!(choice, ToolChoice::Function(_)) {
            format!("({} call)*", self.literal(&self.separator)?)
        } else {
            String::new()
        };
        let optional = if self.optional_open.is_empty() {
            String::new()
        } else {
            format!("({})?", self.literal(&self.optional_open)?)
        };
        let _ = writeln!(
            grammar,
            "calls: {optional} {} call {repeated} {}",
            self.literal(&self.calls_open)?,
            self.literal(&self.calls_close)?,
        );
        let alternatives = chosen
            .iter()
            .map(|(index, _)| format!("call_{index}"))
            .collect::<Vec<_>>()
            .join(" | ");
        let _ = writeln!(
            grammar,
            "call: {} ({alternatives}) {}",
            self.literal(&self.call_open)?,
            self.literal(&self.call_close)?,
        );
        for (index, tool) in chosen {
            match &self.body {
                CallBody::Json { head, middle, tail } => {
                    let name = if self.is_name_quoted() {
                        escaped(&tool.name)
                    } else {
                        tool.name.clone()
                    };
                    let _ = writeln!(
                        grammar,
                        "call_{index}: {} args_{index} {}",
                        self.literal(&format!("{head}{name}{middle}"))?,
                        self.literal(tail)?,
                    );
                    let _ = writeln!(
                        grammar,
                        "args_{index}: %json {}",
                        json_schema(&tool.parameters)
                    );
                }
                CallBody::Xml => xml_rules(&mut grammar, index, tool)?,
            }
        }
        Ok(grammar)
    }

    fn opening(&self) -> String {
        format!("{}{}", self.calls_open, self.call_open)
    }

    fn opening_tag(&self) -> Option<i64> {
        let opening = self.opening();
        let opening = opening.trim_start();
        self.tags
            .iter()
            .find(|(content, _)| opening.starts_with(content.as_str()))
            .map(|&(_, id)| id)
    }

    fn marker(&self) -> &str {
        if self.calls_open.trim().is_empty() {
            self.call_open.trim()
        } else {
            self.calls_open.trim()
        }
    }

    fn head(&self) -> &str {
        match &self.body {
            CallBody::Json { head, .. } => head,
            CallBody::Xml => FUNCTION,
        }
    }

    fn middle(&self) -> &str {
        match &self.body {
            CallBody::Json { middle, .. } => middle,
            CallBody::Xml => "",
        }
    }

    fn tail(&self) -> &str {
        match &self.body {
            CallBody::Json { tail, .. } => tail,
            CallBody::Xml => "",
        }
    }

    fn is_name_quoted(&self) -> bool {
        self.head().ends_with('"')
    }

    fn literal(&self, text: &str) -> Result<String> {
        let mut pieces = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let found = self
                .tags
                .iter()
                .filter_map(|(content, id)| rest.find(content.as_str()).map(|at| (at, content, id)))
                .min_by_key(|&(at, ..)| at);
            let Some((at, content, id)) = found else {
                pieces.push(lark_string(rest)?);
                break;
            };
            if at > 0 {
                pieces.push(lark_string(&rest[..at])?);
            }

            pieces.push(format!("<[{id}]>"));
            rest = &rest[at + content.len()..];
        }
        Ok(if pieces.is_empty() {
            "\"\"".to_owned()
        } else {
            pieces.join(" ")
        })
    }
}

impl ToolCallParser {
    #[must_use]
    pub const fn new(syntax: ToolSyntax, tools: Vec<Tool>) -> Self {
        Self {
            syntax,
            tools,
            buffer: String::new(),
            state: State::Text,
            held: String::new(),
            called: false,
            plain: false,
        }
    }

    pub fn push(&mut self, text: &str) -> Vec<ToolOutput> {
        self.buffer.push_str(text);
        let mut outputs = Vec::new();
        while matches!(self.step(&mut outputs, false), Step::Progress) {}
        outputs
    }

    pub fn finish(&mut self) -> Vec<ToolOutput> {
        let mut outputs = Vec::new();
        while matches!(self.step(&mut outputs, true), Step::Progress) {}
        let rest = mem::take(&mut self.buffer);
        self.give_text(&mut outputs, &rest);
        if !self.called {
            let held = mem::take(&mut self.held);
            if !held.is_empty() {
                outputs.push(ToolOutput::Text(held));
            }
        }
        outputs
    }

    fn step(&mut self, outputs: &mut Vec<ToolOutput>, ended: bool) -> Step {
        if self.buffer.is_empty() && !ended {
            return Step::Wait;
        }

        match mem::replace(&mut self.state, State::Text) {
            State::Text => self.text(outputs, ended),
            State::Between => self.between(ended),
            State::Call(mut call) => match self.call(&mut call, outputs, ended) {
                Step::Progress => {
                    self.state = State::Call(call);
                    Step::Progress
                }
                Step::Wait => {
                    self.state = State::Call(call);
                    Step::Wait
                }
                Step::Done => {
                    self.called = true;
                    if !(self.syntax.calls_open.trim().is_empty()
                        && self.syntax.separator.trim().is_empty())
                    {
                        self.state = State::Between;
                    }
                    Step::Progress
                }
                Step::Fail if call.name.is_some() => {
                    match call.phase {
                        Phase::StringValue => {
                            outputs.push(ToolOutput::Arguments("\"}".to_owned()));
                        }
                        Phase::Parameters | Phase::OtherValue => {
                            outputs.push(ToolOutput::Arguments(
                                close_object(call.parameters).to_owned(),
                            ));
                        }
                        _ => {}
                    }

                    self.called = true;
                    Step::Progress
                }
                Step::Fail => {
                    self.plain = self.syntax.marker().is_empty();
                    self.give_text(outputs, &call.raw);
                    Step::Progress
                }
            },
        }
    }

    fn text(&mut self, outputs: &mut Vec<ToolOutput>, ended: bool) -> Step {
        let marker = self.syntax.marker().to_owned();
        if marker.is_empty() {
            let trimmed = self.buffer.trim_start();
            let optional = self.syntax.optional_open.as_str();
            let open = !(self.plain || self.called);
            if open && !optional.is_empty() {
                if let Some(rest) = trimmed.strip_prefix(optional) {
                    let consumed = self.buffer.len() - rest.len();
                    self.buffer.drain(..consumed);
                    return Step::Progress;
                }

                if optional.starts_with(trimmed) && !ended {
                    return Step::Wait;
                }
            }

            if open && trimmed.is_empty() && !ended {
                return Step::Wait;
            }

            let head = self.syntax.head().trim_start().chars().next();
            if open
                && trimmed
                    .chars()
                    .next()
                    .is_some_and(|first| Some(first) == head)
            {
                self.state = State::Call(Call::new(String::new(), &self.syntax.body));
                return Step::Progress;
            }

            self.plain = true;
            let text = mem::take(&mut self.buffer);
            self.give_text(outputs, &text);
            return Step::Wait;
        }

        if let Some(at) = self.buffer.find(&marker) {
            let before = self.buffer[..at].to_owned();
            self.give_text(outputs, &before);
            self.buffer.drain(..at + marker.len());
            self.state = if self.syntax.calls_open.trim().is_empty() {
                State::Call(Call::new(marker, &self.syntax.body))
            } else {
                State::Between
            };
            return Step::Progress;
        }

        let held = if ended {
            0
        } else {
            (1..marker.len())
                .rev()
                .find(|&length| {
                    marker.is_char_boundary(length) && self.buffer.ends_with(&marker[..length])
                })
                .unwrap_or(0)
        };
        let given = self.buffer.len() - held;
        let text = self.buffer[..given].to_owned();
        self.buffer.drain(..given);
        self.give_text(outputs, &text);
        Step::Wait
    }

    fn between(&mut self, ended: bool) -> Step {
        let trimmed = self.buffer.trim_start();
        let skipped = self.buffer.len() - trimmed.len();
        let call_open = self.syntax.call_open.trim();
        let separator = self.syntax.separator.trim();
        let pieces = [call_open, separator, self.syntax.calls_close.trim()];
        let matched = pieces
            .into_iter()
            .find(|piece| !piece.is_empty() && trimmed.starts_with(piece));
        if let Some(piece) = matched {
            let consumed = skipped + piece.len();
            let raw = self.buffer[skipped..consumed].to_owned();
            self.buffer.drain(..consumed);
            self.state = if piece == call_open {
                State::Call(Call::new(raw, &self.syntax.body))
            } else if piece == separator {
                State::Between
            } else {
                State::Text
            };
            return Step::Progress;
        }

        let partial = trimmed.is_empty()
            || pieces
                .iter()
                .any(|piece| !piece.is_empty() && piece.starts_with(trimmed));
        if partial && !ended {
            self.state = State::Between;
            return Step::Wait;
        }

        self.buffer.drain(..skipped);
        Step::Progress
    }

    fn call(&mut self, call: &mut Call, outputs: &mut Vec<ToolOutput>, ended: bool) -> Step {
        match mem::replace(&mut call.phase, Phase::Head) {
            Phase::Head => {
                let head = self.syntax.head().to_owned();
                match self.matches(&head, ended) {
                    Expect::Matched(text) => {
                        call.raw.push_str(&text);
                        call.phase = Phase::Name;
                        Step::Progress
                    }
                    Expect::Mismatch => Step::Fail,
                    Expect::Short => {
                        call.phase = Phase::Head;
                        Step::Wait
                    }
                }
            }
            Phase::Name => {
                let quoted = self.syntax.is_name_quoted();
                let end = if quoted {
                    closing_quote(&self.buffer)
                } else {
                    self.buffer.find(self.syntax.middle().trim())
                };
                let Some(end) = end else {
                    call.phase = Phase::Name;
                    return if ended { Step::Fail } else { Step::Wait };
                };
                let written = &self.buffer[..end];
                let name = if quoted {
                    serde_json::from_str::<String>(&format!("\"{written}\"")).ok()
                } else {
                    Some(written.trim().to_owned())
                };
                let Some(name) = name.filter(|name| !name.is_empty()) else {
                    return Step::Fail;
                };
                call.raw.push_str(written);
                self.buffer.drain(..end);
                call.phase = Phase::Middle(name);
                Step::Progress
            }
            Phase::Middle(name) => {
                let middle = self.syntax.middle().to_owned();
                match self.matches(&middle, ended) {
                    Expect::Matched(text) => {
                        call.raw.push_str(&text);
                        outputs.push(ToolOutput::CallStart(name.clone()));
                        call.name = Some(name);
                        call.phase = Phase::Arguments(JsonScan::default());
                        Step::Progress
                    }
                    Expect::Mismatch => Step::Fail,
                    Expect::Short => {
                        call.phase = Phase::Middle(name);
                        Step::Wait
                    }
                }
            }
            Phase::Arguments(mut scan) => {
                let mut consumed = self.buffer.len();
                let mut finished = false;
                for (offset, character) in self.buffer.char_indices() {
                    if scan.push(character) {
                        consumed = offset + character.len_utf8();
                        finished = true;
                        break;
                    }
                }

                self.buffer.drain(..consumed);
                let given = scan.take(finished);
                if !given.is_empty() {
                    outputs.push(ToolOutput::Arguments(given));
                }

                if finished {
                    call.phase =
                        Phase::Tail(format!("{}{}", self.syntax.tail(), self.syntax.call_close));
                    return Step::Progress;
                }

                call.phase = Phase::Arguments(scan);
                if ended { Step::Fail } else { Step::Wait }
            }
            Phase::Function => {
                let trimmed = self.buffer.trim_start();
                let skipped = self.buffer.len() - trimmed.len();
                let Some(rest) = trimmed.strip_prefix(FUNCTION) else {
                    call.phase = Phase::Function;
                    return if FUNCTION.starts_with(trimmed) && !ended {
                        Step::Wait
                    } else {
                        Step::Fail
                    };
                };
                let Some(end) = rest.find('>') else {
                    call.phase = Phase::Function;
                    return if ended { Step::Fail } else { Step::Wait };
                };
                let name = rest[..end].to_owned();
                let consumed = skipped + FUNCTION.len() + end + 1;
                call.raw.push_str(&self.buffer[..consumed]);
                self.buffer.drain(..consumed);
                outputs.push(ToolOutput::CallStart(name.clone()));
                call.name = Some(name);
                call.phase = Phase::Parameters;
                Step::Progress
            }
            Phase::Parameters => {
                let trimmed = self.buffer.trim_start();
                let skipped = self.buffer.len() - trimmed.len();
                if let Some(rest) = trimmed.strip_prefix(PARAMETER) {
                    let Some(end) = rest.find('>') else {
                        call.phase = Phase::Parameters;
                        return if ended { Step::Fail } else { Step::Wait };
                    };
                    let after = &rest[end + 1..];
                    if after.is_empty() && !ended {
                        call.phase = Phase::Parameters;
                        return Step::Wait;
                    }

                    let name = rest[..end].to_owned();
                    let consumed =
                        skipped + PARAMETER.len() + end + 1 + usize::from(after.starts_with('\n'));
                    self.buffer.drain(..consumed);
                    let opening = if call.parameters == 0 { "{" } else { ", " };
                    let key = format!("{opening}\"{}\": ", escaped(&name));
                    call.parameters += 1;
                    let string = self
                        .tools
                        .iter()
                        .find(|tool| Some(&tool.name) == call.name.as_ref())
                        .and_then(|tool| tool.property_type(&name))
                        == Some("string");
                    if string {
                        outputs.push(ToolOutput::Arguments(format!("{key}\"")));
                        call.phase = Phase::StringValue;
                    } else {
                        outputs.push(ToolOutput::Arguments(key));
                        call.phase = Phase::OtherValue;
                    }
                    return Step::Progress;
                }

                if let Some(rest) = trimmed.strip_prefix(FUNCTION_CLOSE) {
                    let consumed = self.buffer.len() - rest.len();
                    self.buffer.drain(..consumed);
                    outputs.push(ToolOutput::Arguments(
                        close_object(call.parameters).to_owned(),
                    ));
                    call.phase = Phase::Tail(self.syntax.call_close.clone());
                    return Step::Progress;
                }

                call.phase = Phase::Parameters;
                let partial = PARAMETER.starts_with(trimmed) || FUNCTION_CLOSE.starts_with(trimmed);
                if partial && !ended {
                    Step::Wait
                } else {
                    Step::Fail
                }
            }
            Phase::StringValue => {
                if let Some(end) = self.buffer.find(PARAMETER_CLOSE) {
                    let value = &self.buffer[..end];
                    let value = value.strip_suffix('\n').unwrap_or(value);
                    outputs.push(ToolOutput::Arguments(format!("{}\"", escaped(value))));
                    self.buffer.drain(..end + PARAMETER_CLOSE.len());
                    call.phase = Phase::Parameters;
                    return Step::Progress;
                }

                let held = (1..=VALUE_END.len())
                    .rev()
                    .find(|&length| self.buffer.ends_with(&VALUE_END[..length]))
                    .unwrap_or(0);
                let given = self.buffer.len() - held;
                if given > 0 {
                    outputs.push(ToolOutput::Arguments(escaped(&self.buffer[..given])));
                    self.buffer.drain(..given);
                }

                call.phase = Phase::StringValue;
                if ended { Step::Fail } else { Step::Wait }
            }
            Phase::OtherValue => {
                let Some(end) = self.buffer.find(PARAMETER_CLOSE) else {
                    call.phase = Phase::OtherValue;
                    return if ended { Step::Fail } else { Step::Wait };
                };
                let value = &self.buffer[..end];
                let value = value.strip_suffix('\n').unwrap_or(value);
                let value = serde_json::from_str::<Value>(value)
                    .unwrap_or_else(|_| Value::String(value.to_owned()));
                outputs.push(ToolOutput::Arguments(value.to_string()));
                self.buffer.drain(..end + PARAMETER_CLOSE.len());
                call.phase = Phase::Parameters;
                Step::Progress
            }
            Phase::Tail(tail) => match self.matches(&tail, ended) {
                Expect::Matched(text) => {
                    call.raw.push_str(&text);
                    Step::Done
                }
                Expect::Mismatch => Step::Fail,
                Expect::Short => {
                    call.phase = Phase::Tail(tail);
                    Step::Wait
                }
            },
        }
    }

    fn matches(&mut self, expected: &str, ended: bool) -> Expect {
        // Without a grammar the model may space the fixed text differently, so whitespace on both sides is skipped.
        let expected = expected.split_whitespace().collect::<String>();
        let mut consumed = 0;
        let mut matched = 0;
        for (offset, character) in self.buffer.char_indices() {
            if matched == expected.len() {
                break;
            }

            consumed = offset + character.len_utf8();
            if character.is_whitespace() {
                continue;
            }

            if !expected[matched..].starts_with(character) {
                return Expect::Mismatch;
            }

            matched += character.len_utf8();
        }

        if matched < expected.len() {
            return if ended {
                Expect::Mismatch
            } else {
                Expect::Short
            };
        }

        Expect::Matched(self.buffer.drain(..consumed).collect())
    }

    fn give_text(&mut self, outputs: &mut Vec<ToolOutput>, text: &str) {
        if text.is_empty() {
            return;
        }

        if self.called && text.trim().is_empty() {
            self.held.push_str(text);
            return;
        }

        let text = format!("{}{text}", mem::take(&mut self.held));
        outputs.push(ToolOutput::Text(text));
    }
}

impl Call {
    fn new(raw: String, body: &CallBody) -> Self {
        Self {
            raw,
            name: None,
            parameters: 0,
            phase: match body {
                CallBody::Json { .. } => Phase::Head,
                CallBody::Xml => Phase::Function,
            },
        }
    }
}

impl JsonScan {
    fn push(&mut self, character: char) -> bool {
        if self.quoted.is_none() {
            if character.is_whitespace() {
                return false;
            }

            self.quoted = Some(character == '"');
        }

        self.text.push(character);
        if self.string {
            if self.escaped {
                self.escaped = false;
            } else if character == '\\' {
                self.escaped = true;
            } else if character == '"' {
                self.string = false;
                return self.depth == 0;
            }
            return false;
        }

        match character {
            '"' => self.string = true,
            '{' | '[' => self.depth += 1,
            '}' | ']' => {
                self.depth = self.depth.saturating_sub(1);
                return self.depth == 0;
            }
            _ => {}
        }
        false
    }

    fn take(&mut self, finished: bool) -> String {
        if self.quoted != Some(true) {
            return mem::take(&mut self.text);
        }

        if !finished {
            return String::new();
        }

        let text = mem::take(&mut self.text);
        serde_json::from_str::<String>(&text).unwrap_or(text)
    }
}

fn read(
    template: &ChatTemplate,
    added: &[(String, i64)],
    content: &Content,
    string_arguments: bool,
) -> Option<ToolSyntax> {
    let render = |assistant: Message| {
        let arguments = Map::from_iter([("tools".to_owned(), json!([sample_tool()]))]);
        template
            .render(&[Message::user(USER), assistant], false, &arguments)
            .ok()
    };
    let answer = render(Message::new("assistant", Content::Text(ANSWER.to_owned())))?;
    let one = render(calls_message(content, &[FIRST], string_arguments))?;
    let mut prefix = common_prefix(&answer, &one);
    let mut end_of_region = one.len() - common_suffix(&answer[prefix..], &one[prefix..]);
    for (content, _) in added.iter().filter(|(content, _)| is_markup(content)) {
        for (at, _) in one.match_indices(content.as_str()) {
            let after = at + content.len();
            if at < prefix && prefix < after {
                prefix = at;
            }
            if at < end_of_region && end_of_region < after {
                end_of_region = after;
            }
        }
    }

    let region = &one[prefix..end_of_region];
    let (body, start, end) = locate(region)?;
    let (before, core, after) = (&region[..start], &region[start..end], &region[end..]);
    let mut syntax = ToolSyntax {
        body,
        calls_open: String::new(),
        call_open: before.to_owned(),
        call_close: after.to_owned(),
        separator: String::new(),
        calls_close: String::new(),
        parallel: false,
        string_arguments,
        optional_open: String::new(),
        tags: Vec::new(),
    };
    let second = core.replace(FIRST, SECOND);
    let between =
        render(calls_message(content, &[FIRST, SECOND], string_arguments)).and_then(|two| {
            let rest = two
                .get(prefix..)?
                .strip_prefix(before)?
                .strip_prefix(core)?
                .to_owned();
            let position = rest.find(&second)?;
            (rest[position + second.len()..] == one[prefix + end..])
                .then(|| rest[..position].to_owned())
        });
    if let Some(between) = between {
        let open = common_suffix(before, &between);
        let close = common_prefix(after, &between).min(between.len() - open);
        before[..before.len() - open].clone_into(&mut syntax.calls_open);
        before[before.len() - open..].clone_into(&mut syntax.call_open);
        after[..close].clone_into(&mut syntax.call_close);
        between[close..between.len() - open].clone_into(&mut syntax.separator);
        after[close..].clone_into(&mut syntax.calls_close);
        syntax.parallel = true;
    }

    // Llama 3 renders calls as bare JSON, yet writes its `<|python_tag|>` token before them.
    if syntax.opening().trim().is_empty() && added.iter().any(|(content, _)| content == PYTHON_TAG)
    {
        PYTHON_TAG.clone_into(&mut syntax.optional_open);
    }

    let pieces = [
        &syntax.optional_open,
        &syntax.calls_open,
        &syntax.call_open,
        &syntax.call_close,
        &syntax.separator,
        &syntax.calls_close,
    ];
    let mut tags = added
        .iter()
        .filter(|(content, _)| {
            is_markup(content) && pieces.iter().any(|piece| piece.contains(content.as_str()))
        })
        .cloned()
        .collect::<Vec<_>>();
    tags.sort_by_key(|(content, _)| Reverse(content.len()));
    syntax.tags = tags;
    Some(syntax)
}

fn locate(region: &str) -> Option<(CallBody, usize, usize)> {
    if let Some(start) = region.find(&format!("{FUNCTION}{FIRST}>")) {
        if !region[start..].contains(PARAMETER) {
            return None;
        }

        let end = start + region[start..].find(FUNCTION_CLOSE)? + FUNCTION_CLOSE.len();
        return Some((CallBody::Xml, start, end));
    }

    let arguments = json!({ARGUMENT: VALUE});
    let (start, end, value) = region.match_indices('{').find_map(|(start, _)| {
        let (value, length) = json_value(&region[start..])?;
        Some((start, start + length, value))
    })?;
    if value == arguments {
        let name = region[..start].rfind(FIRST)?;
        let body = CallBody::Json {
            head: String::new(),
            middle: region[name + FIRST.len()..start].to_owned(),
            tail: String::new(),
        };
        return Some((body, name, end));
    }

    let object = value.as_object()?;
    if !object.values().any(|value| value == FIRST) {
        return None;
    }

    let arguments_key = object.iter().find(|(_, value)| **value == arguments)?.0;
    let text = &region[start..end];
    let name = text.find(&format!("\"{FIRST}\""))? + 1;
    let key = text.find(&serde_json::to_string(arguments_key).ok()?)?;
    let colon = key + text[key..].find(':')? + 1;
    let value_start = colon + (text[colon..].len() - text[colon..].trim_start().len());
    if name >= value_start {
        return None;
    }

    let value_end = value_start + json_value(&text[value_start..])?.1;
    let body = CallBody::Json {
        head: text[..name].to_owned(),
        middle: text[name + FIRST.len()..value_start].to_owned(),
        tail: text[value_end..].to_owned(),
    };
    Some((body, start, end))
}

fn json_value(text: &str) -> Option<(Value, usize)> {
    let mut values = Deserializer::from_str(text).into_iter::<Value>();
    let value = values.next()?.ok()?;
    Some((value, values.byte_offset()))
}

fn xml_rules(grammar: &mut String, index: usize, tool: &Tool) -> Result<()> {
    let empty = Map::new();
    let properties = tool.parameters["properties"].as_object().unwrap_or(&empty);
    let required = tool.parameters["required"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>();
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
        "call_{index}: {} params_{index} {}",
        lark_string(&format!("{FUNCTION}{}>\n", tool.name))?,
        lark_string(FUNCTION_CLOSE)?,
    );
    let _ = writeln!(grammar, "params_{index}: {parameters}");
    for (position, (name, schema)) in properties.iter().enumerate() {
        let rule = format!("{index}_{position}");
        let _ = writeln!(
            grammar,
            "param_{rule}: {} value_{rule}",
            lark_string(&format!("{PARAMETER}{name}>\n"))?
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

fn sample_tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": FIRST,
            "description": "A function.",
            "parameters": {
                "type": "object",
                "properties": {ARGUMENT: {"type": "string"}},
                "required": [ARGUMENT],
            },
        },
    })
}

fn calls_message(content: &Content, names: &[&str], string_arguments: bool) -> Message {
    let arguments = json!({ARGUMENT: VALUE});
    let arguments = if string_arguments {
        Value::String(arguments.to_string())
    } else {
        arguments
    };
    let mut message = Message::new("assistant", content.clone());
    message.tool_calls = names
        .iter()
        .map(|name| {
            json!({
                "id": format!("call_{name}"),
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            })
        })
        .collect();
    message
}

fn closing_quote(text: &str) -> Option<usize> {
    let mut escaped = false;
    for (offset, character) in text.char_indices() {
        match character {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '"' => return Some(offset),
            _ => {}
        }
    }
    None
}

fn close_object(parameters: usize) -> &'static str {
    if parameters == 0 { "{}" } else { "}" }
}

fn escaped(text: &str) -> String {
    let quoted = Value::from(text).to_string();
    quoted[1..quoted.len() - 1].to_owned()
}

fn common_prefix(a: &str, b: &str) -> usize {
    a.char_indices()
        .zip(b.chars())
        .find(|((_, x), y)| x != y)
        .map_or_else(|| a.len().min(b.len()), |((at, _), _)| at)
}

fn common_suffix(a: &str, b: &str) -> usize {
    a.chars()
        .rev()
        .zip(b.chars().rev())
        .take_while(|(x, y)| x == y)
        .map(|(x, _)| x.len_utf8())
        .sum()
}
