use std::{
    collections::{BTreeMap, BTreeSet},
    fs, iter,
    path::{Component, Path, PathBuf},
    sync::OnceLock,
};

use proc_macro2::{Span, TokenTree};
use syn::{
    File, Item, ItemUse, LitStr, Macro, UseTree,
    spanned::Spanned as _,
    visit::{self, Visit},
};
use toml_edit::DocumentMut;
use walkdir::{DirEntry, WalkDir};

use super::super::{context::Context, diagnostic::Diagnostic};

const RULE: &str = "require-model-features";

const MODELS: &str = "singe-model/src/model";

const MODEL_MANIFEST: &str = "singe-model/Cargo.toml";

const MANIFESTS: &[&str] = &[
    "singe-model/Cargo.toml",
    "singe-server/Cargo.toml",
    "singe-cli/Cargo.toml",
];

const SCOPES: &[&str] = &["singe-model/src", "singe-server/src", "singe-cli/src"];

const ALLOWED: &[&str] = &[
    "singe-model/src/head/audio.rs",
    "singe-model/src/task/diffusion.rs",
    "singe-model/src/task/vision/image_to_3d.rs",
    "singe-model/src/task/vision/text_to_3d.rs",
    "singe-server/src/api/realtime.rs",
    "singe-server/src/realtime/recognition.rs",
    "singe-server/src/registry.rs",
    "singe-server/src/server.rs",
];

const LIMIT: usize = 250;

const CATEGORY_HELP: &str = "Write the model as `module = \"model_module\"` in its category's `models!`, declare that feature in singe-model/Cargo.toml under `models_<category>`, and list in it the features of the models it uses.";

const MANIFEST_HELP: &str = "Keep singe-model's model features matching its model modules and `models` listing every `models_<category>`, and give each crate `default = [\"full\"]` with `full` listing its other features.";

const OUTSIDE_HELP: &str = "Reach the model through the registry or a head, or gate the code on the model's feature and add the file to the rule's allowed files.";

struct Line {
    module: String,
    module_span: Span,
    feature: String,
    feature_span: Span,
}

struct Declaration {
    span: Span,
    lines: Vec<Line>,
}

#[derive(Default)]
struct Registry {
    models: BTreeMap<String, String>,
    categories: BTreeSet<String>,
}

#[derive(Default)]
struct Paths(Vec<(Vec<String>, Span)>);

impl<'ast> Visit<'ast> for Paths {
    fn visit_item_use(&mut self, item: &'ast ItemUse) {
        flatten(&item.tree, &mut Vec::new(), &mut self.0);
    }

    fn visit_path(&mut self, path: &'ast syn::Path) {
        let segments = path
            .segments
            .iter()
            .map(|segment| segment.ident.to_string())
            .collect();
        self.0.push((segments, path.span()));
        visit::visit_path(self, path);
    }
}

pub fn check(file: &File, context: &Context<'_>) -> Vec<Diagnostic> {
    let Some(root) = context.root else {
        return Vec::new();
    };

    let path = context.path;
    if path == Path::new(MODELS).join("mod.rs") {
        return check_manifests(file, context, root);
    }

    if let Ok(inner) = path.strip_prefix(MODELS) {
        let parts = inner.components().collect::<Vec<_>>();
        return match parts.as_slice() {
            [Component::Normal(category), Component::Normal(name)] if *name == "mod.rs" => {
                check_category(file, context, root, &category.to_string_lossy())
            }
            _ => Vec::new(),
        };
    }

    let is_scoped = SCOPES.iter().any(|scope| path.starts_with(scope));
    let is_allowed = ALLOWED.iter().any(|allowed| path == Path::new(allowed));
    if !is_scoped || is_allowed {
        return Vec::new();
    }

    let registry = registry(root);
    paths(file)
        .into_iter()
        .filter_map(|(segments, span)| {
            let module = named_model(registry, &segments)?;
            Some(context.report(
                RULE,
                span,
                format!("this names model `{module}` outside `singe-model/src/model`"),
                OUTSIDE_HELP,
            ))
        })
        .collect()
}

fn check_category(
    file: &File,
    context: &Context<'_>,
    root: &Path,
    category: &str,
) -> Vec<Diagnostic> {
    let report = |span: Span, message: String| context.report(RULE, span, message, CATEGORY_HELP);
    let Some(declared) = declaration(file) else {
        return vec![context.report_range(
            RULE,
            0..0,
            format!("category `{category}` declares its models without `models!`"),
            CATEGORY_HELP,
        )];
    };
    let Some(features) = features(root, MODEL_MANIFEST) else {
        return vec![report(
            declared.span,
            format!("the features of {MODEL_MANIFEST} do not read"),
        )];
    };

    let registry = registry(root);
    let umbrella = format!("models_{category}");
    let listed = features.get(&umbrella);
    let mut findings = Vec::new();
    for line in &declared.lines {
        let expected = format!("model_{}", line.module);
        if line.feature != expected {
            findings.push(report(
                line.feature_span,
                format!(
                    "model `{}` is declared with feature `{}`, not `{expected}`",
                    line.module, line.feature
                ),
            ));
            continue;
        }

        let Some(edges) = features.get(&expected) else {
            findings.push(report(
                line.feature_span,
                format!("{MODEL_MANIFEST} declares no feature `{expected}`"),
            ));
            continue;
        };
        if listed.is_some_and(|listed| !listed.contains(&expected)) {
            findings.push(report(
                line.feature_span,
                format!("feature `{umbrella}` does not list `{expected}`"),
            ));
        }

        for used in uses(root, category, &line.module, registry) {
            let needed = format!("model_{used}");
            if !edges.contains(&needed) {
                findings.push(report(
                    line.module_span,
                    format!(
                        "model `{}` uses model `{used}`, but feature `{expected}` does not list `{needed}`",
                        line.module
                    ),
                ));
            }
        }
    }

    match listed {
        None => findings.push(report(
            declared.span,
            format!("{MODEL_MANIFEST} declares no feature `{umbrella}`"),
        )),
        Some(listed) => {
            for feature in listed {
                let is_declared = declared
                    .lines
                    .iter()
                    .any(|line| feature.strip_prefix("model_") == Some(line.module.as_str()));
                if !is_declared {
                    findings.push(report(
                        declared.span,
                        format!(
                            "feature `{umbrella}` lists `{feature}`, which this category does not declare"
                        ),
                    ));
                }
            }
        }
    }
    findings
}

fn check_manifests(file: &File, context: &Context<'_>, root: &Path) -> Vec<Diagnostic> {
    let span = file
        .items
        .iter()
        .find_map(|item| match item {
            Item::Const(constant) if constant.ident == "CATEGORIES" => Some(constant.ident.span()),
            _ => None,
        })
        .unwrap_or_else(Span::call_site);
    let report = |message: String| context.report(RULE, span, message, MANIFEST_HELP);
    let mut findings = Vec::new();
    let registry = registry(root);
    match features(root, MODEL_MANIFEST) {
        None => findings.push(report(format!(
            "the features of {MODEL_MANIFEST} do not read"
        ))),
        Some(features) => {
            for name in features.keys() {
                if let Some(module) = name.strip_prefix("model_") {
                    if !registry.models.contains_key(module) {
                        findings.push(report(format!(
                            "feature `{name}` of {MODEL_MANIFEST} names no model module"
                        )));
                    }
                } else if let Some(category) = name.strip_prefix("models_")
                    && !registry.categories.contains(category)
                {
                    findings.push(report(format!(
                        "feature `{name}` of {MODEL_MANIFEST} names no category"
                    )));
                }
            }

            let all = features.get("models").cloned().unwrap_or_default();
            for category in &registry.categories {
                let umbrella = format!("models_{category}");
                if !all.contains(&umbrella) {
                    findings.push(report(format!(
                        "feature `models` of {MODEL_MANIFEST} does not list `{umbrella}`"
                    )));
                }
            }

            let count = features
                .keys()
                .filter(|name| name.starts_with("model_"))
                .count();
            if count > LIMIT {
                findings.push(report(format!(
                    "{MODEL_MANIFEST} declares {count} model features, more than {LIMIT}, as crates.io refuses a crate of more than 300 features"
                )));
            }
        }
    }

    for manifest in MANIFESTS {
        let Some(features) = features(root, manifest) else {
            findings.push(report(format!("the features of {manifest} do not read")));
            continue;
        };
        if features
            .get("default")
            .is_none_or(|default| default != &["full"])
        {
            findings.push(report(format!(
                "feature `default` of {manifest} is not `[\"full\"]`"
            )));
        }

        let Some(full) = features.get("full") else {
            findings.push(report(format!("{manifest} declares no feature `full`")));
            continue;
        };
        for name in features.keys() {
            let is_reached = matches!(name.as_str(), "default" | "full")
                || name.starts_with("model_")
                || name.starts_with("models_");
            if !is_reached && !full.contains(name) {
                findings.push(report(format!(
                    "feature `full` of {manifest} does not list `{name}`"
                )));
            }
        }
    }
    findings
}

fn declaration(file: &File) -> Option<Declaration> {
    file.items.iter().find_map(|item| match item {
        Item::Macro(item)
            if item
                .mac
                .path
                .segments
                .last()
                .is_some_and(|segment| segment.ident == "models") =>
        {
            Some(lines(&item.mac))
        }
        _ => None,
    })
}

fn lines(mac: &Macro) -> Declaration {
    let mut lines = Vec::new();
    let mut tokens = mac.tokens.clone().into_iter();
    while let Some(token) = tokens.next() {
        let TokenTree::Ident(module) = token else {
            continue;
        };
        if !matches!(tokens.next(), Some(TokenTree::Punct(punct)) if punct.as_char() == '=') {
            continue;
        }

        let Some(TokenTree::Literal(literal)) = tokens.next() else {
            continue;
        };
        let Ok(feature) = syn::parse_str::<LitStr>(&literal.to_string()) else {
            continue;
        };
        lines.push(Line {
            module: module.to_string(),
            module_span: module.span(),
            feature: feature.value(),
            feature_span: literal.span(),
        });
    }
    Declaration {
        span: mac.path.span(),
        lines,
    }
}

fn registry(root: &Path) -> &'static Registry {
    static REGISTRY: OnceLock<Registry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut registry = Registry::default();
        let Ok(entries) = fs::read_dir(root.join(MODELS)) else {
            return registry;
        };
        for entry in entries.flatten() {
            if !entry.path().is_dir() {
                continue;
            }

            let category = entry.file_name().to_string_lossy().into_owned();
            let declared = fs::read_to_string(entry.path().join("mod.rs"))
                .ok()
                .and_then(|source| syn::parse_file(&source).ok())
                .and_then(|file| declaration(&file));
            for line in declared.map_or_else(Vec::new, |declared| declared.lines) {
                registry.models.insert(line.module, category.clone());
            }

            registry.categories.insert(category);
        }
        registry
    })
}

fn features(root: &Path, manifest: &str) -> Option<BTreeMap<String, Vec<String>>> {
    let document = fs::read_to_string(root.join(manifest))
        .ok()?
        .parse::<DocumentMut>()
        .ok()?;
    let table = document.get("features")?.as_table()?;
    Some(
        table
            .iter()
            .map(|(name, value)| {
                let entries = value.as_array().map_or_else(Vec::new, |entries| {
                    entries
                        .iter()
                        .filter_map(|entry| entry.as_str().map(str::to_owned))
                        .collect()
                });
                (name.to_owned(), entries)
            })
            .collect(),
    )
}

fn uses(root: &Path, category: &str, module: &str, registry: &Registry) -> BTreeSet<String> {
    let models = root.join(MODELS);
    let single = models.join(category).join(format!("{module}.rs"));
    let files: Vec<PathBuf> = if single.is_file() {
        vec![single]
    } else {
        WalkDir::new(models.join(category).join(module))
            .into_iter()
            .flatten()
            .map(DirEntry::into_path)
            .filter(|path| path.extension().is_some_and(|extension| extension == "rs"))
            .collect()
    };

    let mut used = BTreeSet::new();
    for path in files {
        let Some(base) = module_path(&models, &path) else {
            continue;
        };
        let Some(file) = fs::read_to_string(&path)
            .ok()
            .and_then(|source| syn::parse_file(&source).ok())
        else {
            continue;
        };
        for (segments, _) in paths(&file) {
            if let Some(other) = named_model(registry, &resolved(&base, &segments))
                && other != module
            {
                used.insert(other);
            }
        }
    }
    used
}

fn module_path(models: &Path, path: &Path) -> Option<Vec<String>> {
    let mut parts = path
        .strip_prefix(models)
        .ok()?
        .with_extension("")
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    if parts.last().is_some_and(|last| last == "mod") {
        parts.pop();
    }
    Some(parts)
}

fn resolved(base: &[String], segments: &[String]) -> Vec<String> {
    if !matches!(segments.first().map(String::as_str), Some("super" | "self")) {
        return segments.to_vec();
    }

    let mut module = base.to_vec();
    let mut rest = segments;
    while let Some((first, tail)) = rest.split_first() {
        match first.as_str() {
            "super" => {
                module.pop();
            }
            "self" => {}
            _ => break,
        }

        rest = tail;
    }
    iter::once("model".to_owned())
        .chain(module)
        .chain(rest.iter().cloned())
        .collect()
}

fn named_model(registry: &Registry, segments: &[String]) -> Option<String> {
    segments.windows(3).find_map(|window| {
        let [model, category, module] = window else {
            return None;
        };
        let is_model = model == "model"
            && registry
                .models
                .get(module)
                .is_some_and(|declared| declared == category);
        is_model.then(|| module.clone())
    })
}

fn paths(file: &File) -> Vec<(Vec<String>, Span)> {
    let mut paths = Paths::default();
    paths.visit_file(file);
    paths.0
}

fn flatten(tree: &UseTree, prefix: &mut Vec<String>, found: &mut Vec<(Vec<String>, Span)>) {
    match tree {
        UseTree::Path(path) => {
            prefix.push(path.ident.to_string());
            flatten(&path.tree, prefix, found);
            prefix.pop();
        }
        UseTree::Name(name) => {
            let mut full = prefix.clone();
            full.push(name.ident.to_string());
            found.push((full, name.ident.span()));
        }
        UseTree::Rename(rename) => {
            let mut full = prefix.clone();
            full.push(rename.ident.to_string());
            found.push((full, rename.ident.span()));
        }
        UseTree::Glob(glob) => found.push((prefix.clone(), glob.span())),
        UseTree::Group(group) => {
            for item in &group.items {
                flatten(item, prefix, found);
            }
        }
    }
}
