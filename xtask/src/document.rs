use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::ErrorKind,
    iter,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use proc_macro2::Span;
use quote::ToTokens;
use serde::{
    Deserialize, Deserializer,
    de::{self, DeserializeOwned},
};
use syn::{
    Attribute, Field, File, ForeignItem, ForeignItemFn, ImplItem, ImplItemConst, ImplItemFn,
    ItemConst, ItemEnum, ItemForeignMod, ItemImpl, ItemStatic, ItemStruct, ItemType, ItemUnion,
    ItemUse, Token, Variant,
    parse::ParseStream,
    parse_file, parse_quote,
    token::Brace,
    visit_mut::{self, VisitMut},
};

use crate::utility::workspace_root;

/// Injects scraped API comments into the selected generated binding files.
///
/// An empty `paths` slice selects every entry in the binding documentation catalog.
/// Paths are relative to the workspace root.
/// Existing deprecation attributes always remain; without `comments_only`, an item the docs mark deprecated also gains one.
///
/// # Errors
///
/// Returns an error for an unknown target, unreadable input, invalid JSON or Rust, or an output file that cannot be written.
pub fn document(paths: &[PathBuf], comments_only: bool) -> Result<()> {
    let root = workspace_root()?;
    let targets = document_targets(&root);
    if paths.is_empty() {
        for target in &targets {
            document_binding_file(target, comments_only)?;
        }
    } else {
        for path in paths {
            let path = root.join(path);
            let target = targets
                .iter()
                .find(|target| target.rust_path == path)
                .with_context(|| format!("no documentation target for {}", path.display()))?;
            document_binding_file(target, comments_only)?;
        }
    }

    Ok(())
}

struct DocumentTargetSpec {
    json_paths: &'static [&'static str],
    rust_path: &'static str,
    scope_path: Option<&'static str>,
    scope_module: Option<&'static str>,
}

const DOCUMENT_TARGETS: &[DocumentTargetSpec] = &[
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cublas-13.4.2-api.json"],
        rust_path: "singe-cublas-sys/src/sys_130800.rs",
        scope_path: Some("singe-cublas-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cublas-13.4.2-api.json"],
        rust_path: "singe-cublas-sys/src/sys_lt_130800.rs",
        scope_path: Some("singe-cublas-sys/src/lib.rs"),
        scope_module: Some("lt_bindings"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cublas-13.4.2-api.json"],
        rust_path: "singe-cublas-sys/src/sys_xt_130800.rs",
        scope_path: Some("singe-cublas-sys/src/lib.rs"),
        scope_module: Some("xt_bindings"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cutensor-2.8.1-api.json"],
        rust_path: "singe-cutensor-sys/src/sys_20800.rs",
        scope_path: Some("singe-cutensor-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cutensor-2.8.1-api.json"],
        rust_path: "singe-cutensor-sys/src/mg_20800.rs",
        scope_path: Some("singe-cutensor-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cutensor-2.8.1-api.json"],
        rust_path: "singe-cutensor-sys/src/mp_20800.rs",
        scope_path: Some("singe-cutensor-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cudnn-9.27.0-api.json"],
        rust_path: "singe-cudnn-sys/src/sys_92700.rs",
        scope_path: Some("singe-cudnn-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cusolver-13.4.2-api.json"],
        rust_path: "singe-cusolver-sys/src/sys_12304.rs",
        scope_path: Some("singe-cusolver-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cudss-1.0.0-api.json"],
        rust_path: "singe-cudss-sys/src/sys_10000.rs",
        scope_path: Some("singe-cudss-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cusparse-13.4.2-api.json"],
        rust_path: "singe-cusparse-sys/src/sys_12806.rs",
        scope_path: Some("singe-cusparse-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cufft-13.4.2-api.json"],
        rust_path: "singe-cufft-sys/src/sys_12400.rs",
        scope_path: Some("singe-cufft-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cufft-13.4.2-api.json"],
        rust_path: "singe-cufft-sys/src/device_12400.rs",
        scope_path: Some("singe-cufft-sys/src/lib.rs"),
        scope_module: Some("device"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cufft-13.4.2-api.json"],
        rust_path: "singe-cufft-sys/src/xt_12400.rs",
        scope_path: Some("singe-cufft-sys/src/lib.rs"),
        scope_module: Some("xt"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/curand-13.4.2-api.json"],
        rust_path: "singe-curand-sys/src/sys_10404.rs",
        scope_path: Some("singe-curand-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cuda-driver-13.4.2-api.json"],
        rust_path: "singe-cuda-sys/src/driver_sys_13040.rs",
        scope_path: Some("singe-cuda-sys/src/lib.rs"),
        scope_module: Some("driver"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cuda-driver-13.4.2-api.json"],
        rust_path: "singe-cuda-sys/src/profiler_sys_13040.rs",
        scope_path: Some("singe-cuda-sys/src/lib.rs"),
        scope_module: Some("profiler"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cuda-runtime-13.4.2-api.json"],
        rust_path: "singe-cuda-sys/src/driver_types_sys_13040.rs",
        scope_path: Some("singe-cuda-sys/src/lib.rs"),
        scope_module: Some("runtime"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cuda-runtime-13.4.2-api.json"],
        rust_path: "singe-cuda-sys/src/library_types_sys_13040.rs",
        scope_path: Some("singe-cuda-sys/src/lib.rs"),
        scope_module: Some("library_types"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cuda-runtime-13.4.2-api.json"],
        rust_path: "singe-cuda-sys/src/runtime_sys_13040.rs",
        scope_path: Some("singe-cuda-sys/src/lib.rs"),
        scope_module: Some("runtime"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cufile-1.19.1-api.json"],
        rust_path: "singe-cufile-sys/src/sys_1190.rs",
        scope_path: Some("singe-cufile-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/cupti-13.4.2-api.json"],
        rust_path: "singe-cupti-sys/src/cupti_sys_130401.rs",
        scope_path: Some("singe-cupti-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/nvjitlink-13.4.2-headers.json"],
        rust_path: "singe-cuda-sys/src/nvjitlink_sys_13040.rs",
        scope_path: Some("singe-cuda-sys/src/lib.rs"),
        scope_module: Some("nvjitlink"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/nvrtc-13.4.2-api.json"],
        rust_path: "singe-cuda-sys/src/nvrtc_sys_13040.rs",
        scope_path: Some("singe-cuda-sys/src/lib.rs"),
        scope_module: Some("nvrtc"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/libnvvm-13.4.2-api.json"],
        rust_path: "singe-cuda-sys/src/nvvm_sys_13040.rs",
        scope_path: Some("singe-cuda-sys/src/lib.rs"),
        scope_module: Some("nvvm"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/nvtx-3.6.0-api.json"],
        rust_path: "singe-cuda-sys/src/nvtx_sys_3.rs",
        scope_path: Some("singe-cuda-sys/src/lib.rs"),
        scope_module: Some("nvtx"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/nvcomp-6.0.0-api.json"],
        rust_path: "singe-nvcomp-sys/src/sys_6000.rs",
        scope_path: Some("singe-nvcomp-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/nvcomp-6.0.0-api.json"],
        rust_path: "singe-nvcomp-sys/src/manager_sys.rs",
        scope_path: Some("singe-nvcomp-sys/src/lib.rs"),
        scope_module: Some("manager"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/nvjpeg-13.4.2-api.json"],
        rust_path: "singe-nvjpeg-sys/src/sys_130203.rs",
        scope_path: Some("singe-nvjpeg-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/nvjpeg2000-0.11.0-api.json"],
        rust_path: "singe-nvjpeg-sys/src/k2_sys_1100.rs",
        scope_path: Some("singe-nvjpeg-sys/src/lib.rs"),
        scope_module: Some("k2"),
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/nvml-615-api.json"],
        rust_path: "singe-nvml-sys/src/nvml_sys_13.rs",
        scope_path: Some("singe-nvml-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/nvtiff-0.8.0-api.json"],
        rust_path: "singe-nvtiff-sys/src/sys_800.rs",
        scope_path: Some("singe-nvtiff-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/nccl-2.32.3-api.json"],
        rust_path: "singe-nccl-sys/src/sys_23203.rs",
        scope_path: Some("singe-nccl-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/nvimagecodec-0.9.0-api.json"],
        rust_path: "singe-nvimagecodec-sys/src/sys_900.rs",
        scope_path: Some("singe-nvimagecodec-sys/src/lib.rs"),
        scope_module: None,
    },
    DocumentTargetSpec {
        json_paths: &["xtask/docs/npp-13.4.2-api.json"],
        rust_path: "singe-npp-sys/src/sys_13200.rs",
        scope_path: Some("singe-npp-sys/src/lib.rs"),
        scope_module: None,
    },
];

fn document_targets(root: &Path) -> Vec<DocumentTarget> {
    DOCUMENT_TARGETS
        .iter()
        .map(|spec| DocumentTarget {
            json_paths: spec.json_paths.iter().map(|path| root.join(path)).collect(),
            rust_path: root.join(spec.rust_path),
            scope_path: spec.scope_path.map(|path| root.join(path)),
            scope_module: spec.scope_module,
        })
        .collect()
}

struct DocumentTarget {
    json_paths: Vec<PathBuf>,
    rust_path: PathBuf,
    scope_path: Option<PathBuf>,
    scope_module: Option<&'static str>,
}

fn document_binding_file(target: &DocumentTarget, comments_only: bool) -> Result<()> {
    ensure_rust_path_exists(&target.rust_path)?;

    let source = fs::read_to_string(&target.rust_path)
        .with_context(|| format!("failed to read {}", target.rust_path.display()))?;
    let mut docs = load_docs(&target.json_paths)?;
    let preamble = generated_preamble(&source);
    let mut file = parse_file(&source)
        .with_context(|| format!("failed to parse {}", target.rust_path.display()))?;
    let loader_blocks = expand_loader_blocks(&mut file).with_context(|| {
        format!(
            "failed to parse loader blocks in {}",
            target.rust_path.display()
        )
    })?;
    let mut symbols = load_symbols(
        &file,
        &target.rust_path,
        target.scope_path.as_deref(),
        target.scope_module,
    )?;
    symbols.link_enumerators(&docs.enumerators);
    docs.document_opaque_tags(&file, &symbols);

    BindingDocumenter {
        docs: &docs,
        symbols: &symbols,
        comments_only,
    }
    .visit_file_mut(&mut file);

    let rendered = restore_loader_blocks(&render_file(&file, preamble), &loader_blocks);
    write_if_changed(&target.rust_path, &rendered)?;

    let root = workspace_root()?;
    println!("updated {}", rel(&root, &target.rust_path).display());

    Ok(())
}

fn ensure_rust_path_exists(path: &Path) -> Result<()> {
    match fs::metadata(path) {
        Ok(metadata) if metadata.is_file() => Ok(()),
        Ok(_) => bail!("rust_path is not a file: {}", path.display()),
        Err(error) if error.kind() == ErrorKind::NotFound => {
            bail!("rust_path file does not exist: {}", path.display())
        }
        Err(error) => Err(error).with_context(|| format!("failed to inspect {}", path.display())),
    }
}

fn load_symbols(
    file: &File,
    rust_path: &Path,
    scope_path: Option<&Path>,
    scope_module: Option<&str>,
) -> Result<SymbolIndex> {
    let mut symbols = collect_symbols_from_items(&file.items);

    let Some(scope_path) = scope_path else {
        return Ok(symbols);
    };

    let scope_file = parse_rust_file(scope_path)?;
    let outer = collect_symbols_from_prior_includes(&scope_file.items, scope_path, rust_path)?;
    let Some(module_name) = scope_module else {
        symbols.extend(collect_symbols_from_items(&scope_file.items));
        symbols.extend(outer);
        return Ok(symbols);
    };

    let module_items = scope_file
        .items
        .iter()
        .find_map(|item| match item {
            syn::Item::Mod(module) if module.ident == module_name => {
                module.content.as_ref().map(|(_, items)| items.as_slice())
            }
            _ => None,
        })
        .with_context(|| {
            format!(
                "failed to find module {module_name} in {}",
                scope_path.display()
            )
        })?;
    let module = collect_symbols_from_items(module_items);
    let mut parent = collect_symbols_from_items(&scope_file.items);
    parent.extend(outer);
    // A file included inside a module sees the outer file's items through the module's imports, and links the rest through `super`.
    if imports_all_of_super(module_items) {
        symbols.extend(parent);
    } else {
        symbols.extend(parent.clone().restricted_to(&module.names));
        symbols.outer.push(("super".to_string(), parent));
    }

    symbols.extend(collect_symbols_from_prior_includes(
        module_items,
        scope_path,
        rust_path,
    )?);
    symbols.extend(module);
    for (module, linked) in LINKED_MODULES {
        if *module != module_name {
            continue;
        }
        for linked in *linked {
            let linked_symbols = collect_module_symbols(&scope_file.items, linked, scope_path)?;
            symbols
                .outer
                .push((format!("crate::{linked}"), linked_symbols));
        }
    }
    Ok(symbols)
}

// A module links another module's items only when its features enable that module: `runtime_13_4` enables `driver_13_4`, and the profiler is included only with `driver_13_4`.
const LINKED_MODULES: &[(&str, &[&str])] = &[("runtime", &["driver"]), ("profiler", &["driver"])];

fn collect_module_symbols(
    items: &[syn::Item],
    module_name: &str,
    scope_path: &Path,
) -> Result<SymbolIndex> {
    let module_items = items
        .iter()
        .find_map(|item| match item {
            syn::Item::Mod(module) if module.ident == module_name => {
                module.content.as_ref().map(|(_, items)| items.as_slice())
            }
            _ => None,
        })
        .with_context(|| {
            format!(
                "failed to find module {module_name} in {}",
                scope_path.display()
            )
        })?;
    let mut symbols = collect_symbols_from_items(module_items);
    let scope_dir = scope_path.parent().unwrap_or(scope_path);
    for item in module_items {
        if let Some(include_path) = include_macro_path(item, scope_dir)? {
            symbols.extend(collect_symbols_from_items(
                &parse_rust_file(&include_path)?.items,
            ));
        }
    }

    Ok(symbols)
}

fn imports_all_of_super(items: &[syn::Item]) -> bool {
    items.iter().any(|item| {
        matches!(item, syn::Item::Use(item) if matches!(&item.tree, syn::UseTree::Path(path) if path.ident == "super" && matches!(*path.tree, syn::UseTree::Glob(_))))
    })
}

fn collect_symbols_from_prior_includes(
    items: &[syn::Item],
    scope_path: &Path,
    rust_path: &Path,
) -> Result<SymbolIndex> {
    let mut symbols = SymbolIndex::default();
    let Some(scope_dir) = scope_path.parent() else {
        return Ok(symbols);
    };
    let target_path = rust_path
        .canonicalize()
        .with_context(|| format!("failed to canonicalize {}", rust_path.display()))?;

    let mut includes = Vec::new();
    for item in items {
        let Some(include_path) = include_macro_path(item, scope_dir)? else {
            continue;
        };
        let include_path = include_path
            .canonicalize()
            .with_context(|| format!("failed to canonicalize {}", include_path.display()))?;
        includes.push((cfg_attributes(item), include_path));
    }

    let target_cfg = includes
        .iter()
        .find(|(_, path)| *path == target_path)
        .map(|(cfg, _)| cfg.clone());
    let mut before_target = true;
    for (cfg, include_path) in &includes {
        if *include_path == target_path {
            before_target = false;
            continue;
        }

        // A later file shares its items only when the same features include it, as the runtime's `driver_types` and `runtime` files are.
        if before_target || target_cfg.as_ref() == Some(cfg) {
            let include_file = parse_rust_file(include_path)?;
            symbols.extend(collect_symbols_from_items(&include_file.items));
        }
    }

    Ok(symbols)
}

fn cfg_attributes(item: &syn::Item) -> Vec<String> {
    let syn::Item::Macro(item) = item else {
        return Vec::new();
    };
    item.attrs
        .iter()
        .filter(|attr| attr.path().is_ident("cfg"))
        .map(|attr| attr.to_token_stream().to_string())
        .collect()
}

fn include_macro_path(item: &syn::Item, scope_dir: &Path) -> Result<Option<PathBuf>> {
    let syn::Item::Macro(item) = item else {
        return Ok(None);
    };
    if !item.mac.path.is_ident("include") {
        return Ok(None);
    }

    let path = syn::parse2::<syn::LitStr>(item.mac.tokens.clone())
        .with_context(|| "failed to parse include! path")?;
    Ok(Some(scope_dir.join(path.value())))
}

fn collect_symbols_from_items(items: &[syn::Item]) -> SymbolIndex {
    let mut symbols = SymbolIndex::default();

    for item in items {
        collect_symbols_from_item(item, &mut symbols);
    }

    symbols
}

fn collect_symbols_from_item(item: &syn::Item, symbols: &mut SymbolIndex) {
    match item {
        syn::Item::Const(item) => {
            symbols.insert_name(item.ident.to_string());
        }
        syn::Item::Enum(item) => {
            let enum_name = item.ident.to_string();
            symbols.insert_name(enum_name.clone());
            for variant in &item.variants {
                symbols.insert_variant(variant.ident.to_string(), enum_name.clone());
            }
        }
        syn::Item::Fn(item) => {
            symbols.insert_name(item.sig.ident.to_string());
        }
        syn::Item::ForeignMod(item) => {
            for foreign_item in &item.items {
                match foreign_item {
                    ForeignItem::Fn(function) => {
                        symbols.insert_name(function.sig.ident.to_string());
                    }
                    ForeignItem::Static(item) => {
                        symbols.insert_name(item.ident.to_string());
                    }
                    _ => {}
                }
            }
        }
        syn::Item::Static(item) => {
            symbols.insert_name(item.ident.to_string());
        }
        syn::Item::Struct(item) => {
            symbols.insert_name(item.ident.to_string());
            symbols.insert_fields(&item.ident, item.fields.iter());
            if item.fields.iter().any(|field| {
                field
                    .ident
                    .as_ref()
                    .is_some_and(|name| name.to_string().starts_with("_bitfield_"))
            }) {
                symbols.bitfield_records.insert(item.ident.to_string());
            }
        }
        syn::Item::Trait(item) => {
            symbols.insert_name(item.ident.to_string());
        }
        syn::Item::Type(item) => {
            symbols.insert_name(item.ident.to_string());
            if let syn::Type::Path(path) = item.ty.as_ref()
                && let Some(target) = path.path.get_ident()
            {
                symbols.insert_alias(item.ident.to_string(), target.to_string());
            }
        }
        syn::Item::Union(item) => {
            symbols.insert_name(item.ident.to_string());
            symbols.insert_fields(&item.ident, item.fields.named.iter());
        }
        // bindgen emits a duplicate enum discriminant as an associated const, which a doc link names like a variant.
        syn::Item::Impl(item) if item.trait_.is_none() => {
            if let syn::Type::Path(self_type) = item.self_ty.as_ref()
                && let Some(owner) = self_type.path.get_ident()
            {
                for impl_item in &item.items {
                    if let ImplItem::Const(constant) = impl_item {
                        symbols.insert_variant(constant.ident.to_string(), owner.to_string());
                        if let Some(value) = newtype_constant_value(&constant.expr) {
                            symbols
                                .constant_values
                                .entry(owner.to_string())
                                .or_default()
                                .push((value, constant.ident.to_string()));
                        }
                    }
                }
            }
        }
        syn::Item::Use(item) => collect_symbols_from_use_tree(&item.tree, symbols),
        _ => {}
    }
}

// bindgen writes a newtype enum's constant as `Owner(value)`.
fn newtype_constant_value(expr: &syn::Expr) -> Option<i128> {
    let syn::Expr::Call(call) = expr else {
        return None;
    };
    let [argument] = call.args.iter().collect::<Vec<_>>()[..] else {
        return None;
    };
    integer_literal(argument)
}

fn integer_literal(expr: &syn::Expr) -> Option<i128> {
    match expr {
        syn::Expr::Lit(syn::ExprLit {
            lit: syn::Lit::Int(int),
            ..
        }) => int.base10_parse().ok(),
        syn::Expr::Unary(syn::ExprUnary {
            op: syn::UnOp::Neg(_),
            expr,
            ..
        }) => integer_literal(expr).map(|value| -value),
        _ => None,
    }
}

fn collect_symbols_from_use_tree(tree: &syn::UseTree, symbols: &mut SymbolIndex) {
    match tree {
        syn::UseTree::Name(name) => {
            symbols.insert_name(name.ident.to_string());
        }
        syn::UseTree::Rename(rename) => {
            symbols.insert_alias(rename.rename.to_string(), rename.ident.to_string());
        }
        syn::UseTree::Group(group) => {
            for item in &group.items {
                collect_symbols_from_use_tree(item, symbols);
            }
        }
        syn::UseTree::Path(path) => {
            collect_symbols_from_use_tree(&path.tree, symbols);
        }
        syn::UseTree::Glob(_) => {}
    }
}

fn load_docs(paths: &[PathBuf]) -> Result<DocDatabase> {
    let mut entries = BTreeMap::new();
    let mut enumerators = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut sources = Vec::new();
    if let Some(directory) = paths.first().and_then(|path| path.parent()) {
        // CUDA types also appear in bindings for libraries built on the toolkit.
        for name in [
            "cuda-driver-13.4.2-api.json",
            "cuda-runtime-13.4.2-api.json",
        ] {
            sources.push(directory.join(name));
        }
    }

    sources.extend_from_slice(paths);
    if let Some(directory) = paths.first().and_then(|path| path.parent()) {
        sources.push(directory.join("binding-representations.json"));
    }

    for source in sources {
        let sidecars: Vec<_> = ["-supplement.json", "-headers.json"]
            .into_iter()
            .filter_map(|suffix| {
                let name = source.file_name()?.to_str()?;
                Some(source.with_file_name(name.replace("-api.json", suffix)))
            })
            .filter(|path| path.is_file())
            .collect();
        for (index, path) in iter::once(source).chain(sidecars).enumerate() {
            if !seen.insert(path.clone()) {
                continue;
            }

            let contents = fs::read_to_string(&path)
                .with_context(|| format!("failed to read {}", path.display()))?;
            let path_entries: BTreeMap<String, RawDocEntry> = serde_json::from_str(&contents)
                .with_context(|| format!("failed to parse {}", path.display()))?;
            for (name, entry) in path_entries {
                let mut entry = entry.select_overload();
                for (member, doc) in &entry.members {
                    if let RawMemberDoc::Entry(RawMemberDocEntry {
                        value: Some(value), ..
                    }) = doc
                    {
                        enumerators
                            .entry(member.clone())
                            .or_insert_with(|| (name.clone(), *value));
                    }
                }

                entry.supplemental = index != 0
                    || path
                        .file_name()
                        .is_some_and(|name| name == "binding-representations.json");
                if index == 0
                    && path
                        .file_name()
                        .is_none_or(|name| name != "binding-representations.json")
                {
                    if let Some(previous) = entries.remove(&name) {
                        entry.fill_missing(previous);
                    }

                    entries.insert(name, entry);
                } else if let Some(existing) = entries.get_mut(&name) {
                    existing.fill_missing(entry);
                } else {
                    entries.insert(name, entry);
                }
            }
        }
    }

    let mut docs = DocDatabase::from_entries(entries);
    docs.enumerators = enumerators;
    Ok(docs)
}

fn parse_rust_file(path: &Path) -> Result<File> {
    let source =
        fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
    let mut file =
        parse_file(&source).with_context(|| format!("failed to parse {}", path.display()))?;
    expand_loader_blocks(&mut file)
        .with_context(|| format!("failed to parse loader blocks in {}", path.display()))?;
    Ok(file)
}

// The bindgen recipes rewrite each `extern "C"` block into a `singe_loader::functions!` block, whose functions the documenter must still see.
// Each block becomes an `extern "C"` block again, and the returned headers, one per top-level foreign block in order, restore it after rendering.
fn expand_loader_blocks(file: &mut File) -> Result<Vec<Option<String>>> {
    let mut headers = Vec::new();
    for item in &mut file.items {
        match item {
            syn::Item::ForeignMod(_) => headers.push(None),
            syn::Item::Macro(block) if is_loader_macro(&block.mac.path) => {
                let (library, items) = block.mac.parse_body_with(parse_loader_body)?;
                headers.push(Some(format!("singe_loader::functions! {{ {library};")));
                *item = syn::Item::ForeignMod(ItemForeignMod {
                    attrs: block.attrs.clone(),
                    unsafety: Some(Token![unsafe](Span::call_site())),
                    abi: parse_quote!(extern "C"),
                    brace_token: Brace::default(),
                    items,
                });
            }
            _ => {}
        }
    }
    Ok(headers)
}

fn is_loader_macro(path: &syn::Path) -> bool {
    let segments = path
        .segments
        .iter()
        .map(|segment| segment.ident.to_string())
        .collect::<Vec<_>>();
    segments == ["singe_loader", "functions"]
}

fn parse_loader_body(input: ParseStream<'_>) -> syn::Result<(String, Vec<ForeignItem>)> {
    let library = input.parse::<syn::Path>()?;
    input.parse::<Token![;]>()?;
    let mut items = Vec::new();
    while !input.is_empty() {
        items.push(input.parse()?);
    }

    let library = library
        .segments
        .iter()
        .map(|segment| segment.ident.to_string())
        .collect::<Vec<_>>()
        .join("::");
    Ok((library, items))
}

fn restore_loader_blocks(rendered: &str, headers: &[Option<String>]) -> String {
    let mut headers = headers.iter();
    rendered
        .lines()
        .map(|line| {
            if line == "unsafe extern \"C\" {"
                && let Some(Some(header)) = headers.next()
            {
                header.as_str()
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

fn generated_preamble(source: &str) -> Option<&str> {
    if !source.starts_with("/*") {
        return None;
    }

    let end = source.find("*/")? + 2;
    Some(source[..end].trim_end())
}

fn render_file(file: &File, preamble: Option<&str>) -> String {
    let body = prettyplease::unparse(file);
    match preamble {
        Some(preamble) => format!("{preamble}\n\n{body}"),
        None => body,
    }
}

fn write_if_changed(path: &Path, contents: &str) -> Result<()> {
    match fs::read_to_string(path) {
        Ok(existing) if existing == contents => return Ok(()),
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => {
            return Err(error).with_context(|| format!("failed to read {}", path.display()));
        }
    }

    fs::write(path, contents).with_context(|| format!("failed to write {}", path.display()))
}

fn rel<'a>(root: &'a Path, path: &'a Path) -> &'a Path {
    path.strip_prefix(root).unwrap_or(path)
}

#[derive(Debug, Default, Deserialize)]
struct RawDocEntry {
    #[serde(skip)]
    supplemental: bool,
    #[serde(default)]
    doc: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    overloads: Vec<Self>,
    #[serde(default)]
    notes: Vec<RawNoteDoc>,
    #[serde(default)]
    see_also: Vec<RawReferenceDoc>,
    #[serde(default)]
    deprecated: Option<bool>,
    #[serde(default)]
    parameters: BTreeMap<String, RawParameterDocEntry>,
    #[serde(default)]
    return_value: Option<RawReturnValueDoc>,
    #[serde(default)]
    members: BTreeMap<String, RawMemberDoc>,
    #[serde(default)]
    fields: BTreeMap<String, RawMemberDoc>,
    #[serde(default)]
    children: BTreeMap<String, RawMemberDoc>,
    #[serde(default)]
    member_ranges: Vec<RawMemberRangeDoc>,
}

impl RawDocEntry {
    // The C declaration documents a binding; a C++ overload, such as a template, does not.
    // An entry whose overloads leave no single C declaration documents nothing.
    fn select_overload(self) -> Self {
        if self.overloads.is_empty() {
            return self;
        }

        let mut candidates = self
            .overloads
            .into_iter()
            .filter(|overload| overload.language.as_deref() == Some("c"))
            .collect::<Vec<_>>();
        if candidates.len() == 1 {
            candidates.remove(0)
        } else {
            Self::default()
        }
    }

    fn fill_missing(&mut self, other: Self) {
        // Notes and references belong to the description they came with.
        if self.doc.trim().is_empty() {
            self.doc = other.doc;
            self.notes = other.notes;
            self.see_also = other.see_also;
        }

        self.deprecated = self.deprecated.or(other.deprecated);
        for (name, value) in other.parameters {
            let existing = self
                .parameters
                .entry(name)
                .or_insert_with(|| RawParameterDocEntry { doc: String::new() });
            if existing.doc.trim().is_empty() {
                existing.doc = value.doc;
            }
        }

        if self.return_value.is_none() {
            self.return_value = other.return_value;
        }
        for (target, additional) in [
            (&mut self.members, other.members),
            (&mut self.fields, other.fields),
            (&mut self.children, other.children),
        ] {
            for (name, value) in additional {
                if let Some(existing) = target.get_mut(&name) {
                    existing.fill_missing(value);
                } else {
                    target.insert(name, value);
                }
            }
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawMemberDoc {
    Entry(RawMemberDocEntry),
    Text(String),
}

impl RawMemberDoc {
    fn fill_missing(&mut self, other: Self) {
        let additional = RawMemberDocEntry::from(other);
        let doc = match self {
            Self::Entry(entry) => &mut entry.doc,
            Self::Text(text) => text,
        };
        if doc.trim().is_empty() {
            *doc = additional.doc;
        }
    }
}

#[derive(Debug, Deserialize)]
struct RawMemberDocEntry {
    #[serde(default)]
    doc: String,
    #[serde(default)]
    notes: Vec<RawNoteDoc>,
    #[serde(default)]
    deprecated: Option<bool>,
    #[serde(default)]
    value: Option<i64>,
}

impl From<RawMemberDoc> for RawMemberDocEntry {
    fn from(value: RawMemberDoc) -> Self {
        match value {
            RawMemberDoc::Entry(entry) => entry,
            RawMemberDoc::Text(doc) => Self {
                doc,
                notes: Vec::new(),
                deprecated: None,
                value: None,
            },
        }
    }
}

#[derive(Debug, Deserialize)]
struct RawParameterDocEntry {
    #[serde(default)]
    doc: String,
}

#[derive(Debug, Deserialize)]
struct RawReturnValueDoc {
    #[serde(default)]
    kind: String,
    #[serde(default, rename = "type")]
    type_name: String,
    #[serde(default)]
    doc: String,
    #[serde(default, deserialize_with = "deserialize_in_order")]
    variants: Vec<(String, RawReturnVariantDocEntry)>,
}

// The workspace's `serde_json` keeps an object's order, which is the order the page lists the values in.
fn deserialize_in_order<'de, D, T>(deserializer: D) -> Result<Vec<(String, T)>, D::Error>
where
    D: Deserializer<'de>,
    T: DeserializeOwned,
{
    serde_json::Map::<String, serde_json::Value>::deserialize(deserializer)?
        .into_iter()
        .map(|(name, value)| {
            serde_json::from_value(value)
                .map(|value| (name, value))
                .map_err(de::Error::custom)
        })
        .collect()
}

#[derive(Debug, Deserialize)]
struct RawReturnVariantDocEntry {
    #[serde(default)]
    doc: String,
    #[serde(default)]
    uri: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawNoteDoc {
    #[serde(rename = "type")]
    kind: String,
    doc: String,
}

#[derive(Debug, Deserialize)]
struct RawReferenceDoc {
    name: String,
    #[serde(default)]
    uri: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawMemberRangeDoc {
    name: String,
    prefix: String,
    suffix: String,
    start: u32,
    end: u32,
}

#[derive(Debug)]
struct DocDatabase {
    entries: BTreeMap<String, DocEntry>,
    placeholder_entries: Vec<PlaceholderDocEntry>,
    // Each C enumerator's enum and value, from whichever source records the value.
    enumerators: BTreeMap<String, (String, i64)>,
}

#[derive(Debug)]
struct DocEntry {
    supplemental: bool,
    item_doc: Option<String>,
    description: Option<String>,
    see_also: Vec<ReferenceDoc>,
    // Header comments never state deprecation, so `None` lets another entry for the item decide.
    deprecated: Option<bool>,
    parameters: BTreeMap<String, String>,
    return_value: Option<ReturnValueDoc>,
    exact_members: BTreeMap<String, String>,
    exact_member_deprecated: BTreeMap<String, bool>,
    ranged_members: Vec<MemberRangeDoc>,
}

#[derive(Debug)]
struct ReturnValueDoc {
    kind: String,
    type_name: String,
    doc: Option<String>,
    variants: Vec<ReturnVariantDoc>,
}

#[derive(Debug)]
struct ReturnVariantDoc {
    name: String,
    doc: String,
    uri: Option<String>,
}

#[derive(Debug)]
struct ReferenceDoc {
    name: String,
    uri: Option<String>,
}

#[derive(Debug)]
struct PlaceholderDocEntry {
    template_name: String,
    entry: DocEntry,
}

#[derive(Debug)]
struct MemberRangeDoc {
    prefix: String,
    suffix: String,
    start: u32,
    end: u32,
    doc: String,
    deprecated: Option<bool>,
}

#[derive(Debug, Default, Clone)]
struct SymbolIndex {
    names: BTreeSet<String>,
    aliases: BTreeMap<String, String>,
    variant_owners: BTreeMap<String, BTreeSet<String>>,
    // The value of each constant bindgen emits on a newtype enum, by the enum.
    constant_values: BTreeMap<String, Vec<(i128, String)>>,
    // C enumerators without a binding of their own, and the constant with their value.
    enumerator_paths: BTreeMap<String, String>,
    // The named fields of each structure and union.
    fields: BTreeMap<String, BTreeSet<String>>,
    bitfield_records: BTreeSet<String>,
    // Items of other modules, with the path a doc link takes to reach them, such as `super` for the parent module of a file included inside a module.
    outer: Vec<(String, Self)>,
}

impl SymbolIndex {
    fn insert_name(&mut self, name: String) {
        self.names.insert(name);
    }

    fn insert_fields<'a>(&mut self, record: &syn::Ident, fields: impl Iterator<Item = &'a Field>) {
        let names = fields
            .filter_map(|field| field.ident.as_ref().map(ToString::to_string))
            .collect::<BTreeSet<_>>();
        if !names.is_empty() {
            self.fields.insert(record.to_string(), names);
        }
    }

    fn insert_alias(&mut self, alias: String, target: String) {
        self.names.insert(alias.clone());
        self.aliases.insert(alias, target);
    }

    fn insert_variant(&mut self, variant: String, owner: String) {
        self.names.insert(variant.clone());
        self.variant_owners
            .entry(variant)
            .or_default()
            .insert(owner);
    }

    fn contains_name(&self, name: &str) -> bool {
        self.names.contains(name)
    }

    // Follows aliases through this module and the modules it links, as the runtime's `cudaDeviceAttr` names the driver's `CUdevice_attribute`, an alias of `CUdevice_attribute_enum`.
    fn resolve_alias_chain(&self, name: &str) -> String {
        let mut name = name.to_string();
        let mut seen = BTreeSet::new();
        while seen.insert(name.clone())
            && let Some(target) = iter::once(self)
                .chain(self.outer.iter().map(|(_, outer)| outer))
                .find_map(|index| index.alias_target(&name))
        {
            name = target.to_string();
        }

        name
    }

    fn constant_with_value(&self, owner: &str, value: i128) -> Option<&str> {
        iter::once(self)
            .chain(self.outer.iter().map(|(_, outer)| outer))
            .find_map(|index| {
                index
                    .constant_values
                    .get(owner)?
                    .iter()
                    .find(|(constant, _)| *constant == value)
                    .map(|(_, name)| name.as_str())
            })
    }

    // A C enumerator with no binding of its own names the constant with its value on the enum's binding.
    // The runtime's `cudaErrorInvalidValue` becomes `cudaError_t::CUDA_ERROR_INVALID_VALUE`, since the runtime module takes `cudaError_t` from the driver.
    fn link_enumerators(&mut self, enumerators: &BTreeMap<String, (String, i64)>) {
        let mut paths = BTreeMap::new();
        for (member, (owner, value)) in enumerators {
            if self.contains_name(member) {
                continue;
            }

            let path = [owner.clone(), format!("{owner}_t")]
                .into_iter()
                .filter(|binding| self.contains_name(binding))
                .find_map(|binding| {
                    let target = self.resolve_alias_chain(&binding);
                    let constant = self.constant_with_value(&target, i128::from(*value))?;
                    Some(format!("{binding}::{constant}"))
                });
            if let Some(path) = path {
                paths.insert(member.clone(), path);
            }
        }

        self.enumerator_paths = paths;
    }

    fn alias_target(&self, alias: &str) -> Option<&str> {
        self.aliases.get(alias).map(String::as_str)
    }

    fn aliases_for_target(&self, target: &str) -> Vec<&str> {
        self.aliases
            .iter()
            .filter(|(_, t)| *t == target)
            .map(|(a, _)| a.as_str())
            .collect()
    }

    fn resolve_variant_path(&self, variant: &str) -> Option<String> {
        let owners = self.variant_owners.get(variant)?;
        if owners.len() != 1 {
            return None;
        }

        owners
            .iter()
            .next()
            .map(|owner| format!("{owner}::{variant}"))
    }

    // An alias such as the runtime's `cudaError_t` can name a type of another module, whose constants that module's index holds.
    fn contains_variant_path(&self, owner: &str, variant: &str) -> bool {
        let owner = self.aliases.get(owner).map_or(owner, String::as_str);
        iter::once(self)
            .chain(self.outer.iter().map(|(_, outer)| outer))
            .any(|index| {
                index
                    .variant_owners
                    .get(variant)
                    .is_some_and(|owners| owners.contains(owner))
            })
    }

    fn restricted_to(self, visible: &BTreeSet<String>) -> Self {
        let aliases = self
            .aliases
            .into_iter()
            .filter(|(alias, _)| visible.contains(alias))
            .collect::<BTreeMap<_, _>>();
        let owner_visible = |owner: &String| {
            visible.contains(owner) || aliases.values().any(|target| target == owner)
        };
        let variant_owners = self
            .variant_owners
            .into_iter()
            .filter_map(|(variant, owners)| {
                let owners = owners
                    .into_iter()
                    .filter(owner_visible)
                    .collect::<BTreeSet<_>>();
                (!owners.is_empty()).then_some((variant, owners))
            })
            .collect();
        Self {
            names: self.names.intersection(visible).cloned().collect(),
            bitfield_records: self
                .bitfield_records
                .intersection(visible)
                .cloned()
                .collect(),
            constant_values: self
                .constant_values
                .into_iter()
                .filter(|(owner, _)| owner_visible(owner))
                .collect(),
            enumerator_paths: BTreeMap::new(),
            fields: self
                .fields
                .into_iter()
                .filter(|(record, _)| owner_visible(record))
                .collect(),
            aliases,
            variant_owners,
            outer: Vec::new(),
        }
    }

    fn extend(&mut self, other: Self) {
        self.names.extend(other.names);
        self.aliases.extend(other.aliases);
        self.bitfield_records.extend(other.bitfield_records);
        for (owner, values) in other.constant_values {
            self.constant_values
                .entry(owner)
                .or_default()
                .extend(values);
        }

        self.enumerator_paths.extend(other.enumerator_paths);
        self.fields.extend(other.fields);
        for (variant, owners) in other.variant_owners {
            self.variant_owners
                .entry(variant)
                .or_default()
                .extend(owners);
        }
    }
}

impl DocDatabase {
    fn document_opaque_tags(&mut self, file: &File, symbols: &SymbolIndex) {
        for item in &file.items {
            let syn::Item::Type(alias) = item else {
                continue;
            };
            let syn::Type::Ptr(pointer) = alias.ty.as_ref() else {
                continue;
            };
            let syn::Type::Path(target) = pointer.elem.as_ref() else {
                continue;
            };
            let Some(target) = target.path.get_ident() else {
                continue;
            };
            let opaque = file.items.iter().any(|item| {
                matches!(item, syn::Item::Struct(item) if item.ident == *target
                    && item.fields.len() == 1
                    && item.fields.iter().all(|field| field.ident.as_ref().is_some_and(|name| name == "_unused")))
            });
            if opaque && self.find_item_doc(&target.to_string(), symbols).is_none() {
                self.entries.insert(
                    target.to_string(),
                    DocEntry::from_raw(&target.to_string(), RawDocEntry {
                        doc: format!("Incomplete native type used by `{}` handles. The native API owns its layout.", alias.ident),
                        ..RawDocEntry::default()
                    }),
                );
            }
        }
    }

    fn from_entries(entries: BTreeMap<String, RawDocEntry>) -> Self {
        let mut exact_entries = BTreeMap::new();
        let mut placeholder_entries = Vec::new();

        for (name, entry) in entries {
            let entry = DocEntry::from_raw(&name, entry);
            if name.contains("<t>") || name.contains("<t1><t2>") {
                placeholder_entries.push(PlaceholderDocEntry {
                    template_name: name,
                    entry,
                });
            } else {
                exact_entries.insert(name, entry);
            }
        }

        Self {
            entries: exact_entries,
            placeholder_entries,
            enumerators: BTreeMap::new(),
        }
    }

    // Scraped entries come before header comments under any of the item's names, as `cuMemAlloc` documents `cuMemAlloc_v2` better than the header comment of `cuMemAlloc_v2` does.
    fn find_item_doc(&self, name: &str, symbols: &SymbolIndex) -> Option<String> {
        [true, false]
            .into_iter()
            .find_map(|primary| self.find_item_doc_from(name, symbols, primary))
    }

    fn find_item_doc_from(
        &self,
        name: &str,
        symbols: &SymbolIndex,
        primary: bool,
    ) -> Option<String> {
        for candidate in binding_name_candidates(name) {
            if let Some(doc) = self.item_doc(candidate.as_str(), primary) {
                return Some(doc);
            }

            if let Some((entry, arguments)) = self.find_placeholder_entry(&candidate)
                && entry.supplemental != primary
                && let Some(doc) = &entry.item_doc
            {
                return Some(expand_type_argument_doc(doc, &arguments, symbols));
            }
        }

        for alias in symbols.aliases_for_target(name) {
            if let Some(doc) = self.item_doc(alias, primary) {
                return Some(doc);
            }
        }

        let mut target = name;
        let mut seen = BTreeSet::new();
        while let Some(next) = symbols.aliases.get(target)
            && seen.insert(next)
        {
            for candidate in binding_name_candidates(next) {
                if let Some(doc) = self.item_doc(&candidate, primary) {
                    return Some(doc);
                }
            }

            target = next;
        }

        None
    }

    fn find_placeholder_entry(&self, name: &str) -> Option<(&DocEntry, BTreeMap<String, String>)> {
        self.placeholder_entries.iter().find_map(|placeholder| {
            let arguments = match_type_arguments(&placeholder.template_name, name)?;
            Some((&placeholder.entry, arguments))
        })
    }

    fn item_doc(&self, name: &str, primary: bool) -> Option<String> {
        self.entries
            .get(name)
            .filter(|entry| entry.supplemental != primary)
            .and_then(|entry| entry.item_doc.clone())
    }

    fn find_member_doc(&self, parent: &str, member: &str, symbols: &SymbolIndex) -> Option<&str> {
        self.find_entries(parent, symbols)
            .into_iter()
            .find_map(|entry| {
                entry.find_member_doc(member).or_else(|| {
                    member
                        .strip_suffix('_')
                        .and_then(|name| entry.find_member_doc(name))
                })
            })
            .or_else(|| self.entries.get(member)?.item_doc.as_deref())
    }

    fn find_entry(&self, name: &str, symbols: &SymbolIndex) -> Option<&DocEntry> {
        self.find_entries(name, symbols).into_iter().next()
    }

    // An item can have entries under several names, such as `nvmlReturn_enum` from the headers and `nvmlReturn_t` from the API pages, and only some of them state whether it is deprecated.
    // Scraped entries come first, then header comments, each in the order of the item's names.
    fn find_entries(&self, name: &str, symbols: &SymbolIndex) -> Vec<&DocEntry> {
        let mut entries = binding_name_candidates(name)
            .iter()
            .filter_map(|candidate| self.entries.get(candidate.as_str()))
            .chain(
                symbols
                    .aliases_for_target(name)
                    .into_iter()
                    .filter_map(|alias| self.entries.get(alias)),
            )
            .collect::<Vec<_>>();
        entries.sort_by_key(|entry| entry.supplemental);
        entries
    }

    fn find_deprecated(&self, name: &str, symbols: &SymbolIndex) -> bool {
        self.find_entries(name, symbols)
            .iter()
            .find_map(|entry| entry.deprecated)
            .unwrap_or(false)
    }

    fn find_member_deprecated(&self, parent: &str, member: &str, symbols: &SymbolIndex) -> bool {
        self.find_entries(parent, symbols)
            .iter()
            .find_map(|entry| entry.find_member_deprecated(member))
            .unwrap_or(false)
    }
}

impl DocEntry {
    fn from_raw(name: &str, entry: RawDocEntry) -> Self {
        let RawDocEntry {
            supplemental,
            doc,
            language: _,
            overloads: _,
            notes,
            see_also,
            deprecated,
            parameters,
            return_value,
            members,
            fields,
            children,
            member_ranges,
        } = entry;
        let mut exact_members = BTreeMap::new();
        let mut exact_member_deprecated = BTreeMap::new();
        let mut ranged_members = Vec::new();

        for (name, member) in children.into_iter().chain(members).chain(fields) {
            let member = RawMemberDocEntry::from(member);
            let member_doc = build_description(&member.doc, &member.notes).unwrap_or_default();
            if let Some(deprecated) = member.deprecated {
                exact_member_deprecated.insert(name.clone(), deprecated);
            }

            if !member_doc.is_empty() {
                exact_members.insert(name, member_doc);
            }
        }

        for range in member_ranges {
            let Some(doc) = exact_members.get(&range.name).cloned() else {
                continue;
            };
            ranged_members.push(MemberRangeDoc {
                prefix: range.prefix,
                suffix: range.suffix,
                start: range.start,
                end: range.end,
                doc,
                deprecated: exact_member_deprecated.get(&range.name).copied(),
            });
        }

        let description = build_description(&doc, &notes);
        // NVIDIA's lists can name the item itself or name another item twice.
        let mut listed = BTreeSet::new();
        let see_also = see_also
            .into_iter()
            .filter(|reference| {
                let (symbol, suffix) = split_reference_name(&reference.name);
                (symbol != name || suffix == CPP_API_SUFFIX)
                    && listed.insert((symbol.to_string(), suffix.to_string()))
            })
            .map(|reference| ReferenceDoc {
                name: reference.name,
                uri: reference.uri,
            })
            .collect::<Vec<_>>();
        Self {
            supplemental,
            item_doc: build_item_doc(description.as_deref(), &see_also),
            description,
            see_also,
            deprecated,
            parameters: parameters
                .into_iter()
                .filter_map(|(name, entry)| {
                    let doc = entry.doc.trim();
                    (!doc.is_empty()).then(|| (name, doc.to_string()))
                })
                .collect(),
            return_value: build_return_value_doc(return_value),
            exact_members,
            exact_member_deprecated,
            ranged_members,
        }
    }

    fn find_member_doc(&self, member: &str) -> Option<&str> {
        if let Some(doc) = self.exact_members.get(member) {
            return Some(doc);
        }

        self.ranged_members
            .iter()
            .find(|range| range.matches(member))
            .map(|range| range.doc.as_str())
    }

    fn find_member_deprecated(&self, member: &str) -> Option<bool> {
        if let Some(deprecated) = self.exact_member_deprecated.get(member) {
            return Some(*deprecated);
        }

        self.ranged_members
            .iter()
            .find(|range| range.matches(member))
            .and_then(|range| range.deprecated)
    }
}

impl MemberRangeDoc {
    fn matches(&self, member: &str) -> bool {
        let Some(member) = ParsedNumericName::parse(member) else {
            return false;
        };

        member.prefix == self.prefix
            && member.suffix == self.suffix
            && (self.start..=self.end).contains(&member.number)
    }
}

struct ParsedNumericName {
    prefix: String,
    number: u32,
    suffix: String,
}

impl ParsedNumericName {
    fn parse(name: &str) -> Option<Self> {
        let start = name.find(|ch: char| ch.is_ascii_digit())?;
        let end = name[start..]
            .find(|ch: char| !ch.is_ascii_digit())
            .map_or(name.len(), |offset| start + offset);

        Some(Self {
            prefix: name[..start].to_string(),
            number: name[start..end].parse().ok()?,
            suffix: name[end..].to_string(),
        })
    }
}

fn binding_name_candidates(name: &str) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut pending = vec![name.to_string()];
    let mut candidates = Vec::new();

    while let Some(candidate) = pending.pop() {
        if !seen.insert(candidate.clone()) {
            continue;
        }

        if let Some(stripped) = candidate.strip_suffix("_st") {
            pending.push(format!("{stripped}_t"));
        }

        if let Some(stripped) = candidate.strip_suffix("_enum") {
            pending.push(stripped.to_string());
            pending.push(format!("{stripped}_t"));
        }

        if let Some((base, version)) = candidate.rsplit_once("_v")
            && !version.is_empty()
            && version.chars().all(|digit| digit.is_ascii_digit())
        {
            pending.push(base.to_string());
        }

        if candidate.starts_with("__nvJitLink") {
            let mut parts = candidate.rsplitn(3, '_');
            if let (Some(minor), Some(major), Some(base)) =
                (parts.next(), parts.next(), parts.next())
                && !major.is_empty()
                && !minor.is_empty()
                && major
                    .chars()
                    .chain(minor.chars())
                    .all(|digit| digit.is_ascii_digit())
            {
                pending.push(base.trim_start_matches('_').to_owned());
            }
        }

        for suffix in ["_v2_64", "_64", "_ptsz", "_ptds"] {
            if let Some(stripped) = candidate.strip_suffix(suffix) {
                pending.push(stripped.to_string());
            }
        }

        // The native dot/ger reference pages group conjugated and
        // unconjugated complex entry points under the same <t> template.
        if let Some(operation) = candidate.strip_prefix("cublas")
            && let Some(operation) = operation.strip_prefix(['C', 'Z'])
            && matches!(operation, "dotu" | "dotc" | "geru" | "gerc")
        {
            pending.push(candidate[..candidate.len() - 1].to_owned());
        }

        // cuSOLVER reference pages group complex unitary/Hermitian routines
        // under the corresponding orthogonal/symmetric routine template.
        if let Some(operation) = candidate.strip_prefix("cusolverDn")
            && let Some(grouped) =
                operation
                    .strip_prefix(['C', 'Z'])
                    .and_then(|operation| match operation {
                        "ungqr" => Some("orgqr"),
                        "unmqr" => Some("ormqr"),
                        "ungbr" => Some("orgbr"),
                        "hetrd" => Some("sytrd"),
                        "ungtr" => Some("orgtr"),
                        "unmtr" => Some("ormtr"),
                        "heevd" => Some("syevd"),
                        "heevdx" => Some("syevdx"),
                        "hegvd" => Some("sygvd"),
                        "hegvdx" => Some("sygvdx"),
                        "heevj" => Some("syevj"),
                        "heevjBatched" => Some("syevjBatched"),
                        "hegvj" => Some("sygvj"),
                        _ => None,
                    })
        {
            pending.push(format!("cusolverDn{}{grouped}", &operation[..1]));
        }

        candidates.push(candidate);
    }

    candidates
}

fn match_type_arguments(template: &str, concrete: &str) -> Option<BTreeMap<String, String>> {
    if let Some((prefix, suffix)) = template.split_once("<t>") {
        let middle = concrete.strip_prefix(prefix)?.strip_suffix(suffix)?;
        return (!middle.is_empty()).then(|| BTreeMap::from([("t".to_owned(), middle.to_owned())]));
    }

    let (prefix, suffix) = template.split_once("<t1><t2>")?;
    let middle = concrete.strip_prefix(prefix)?.strip_suffix(suffix)?;
    let mut characters = middle.chars();
    let (Some(input), Some(internal), None) =
        (characters.next(), characters.next(), characters.next())
    else {
        return None;
    };
    (input.is_ascii_uppercase() && internal.is_ascii_uppercase()).then(|| {
        BTreeMap::from([
            ("t1".to_owned(), input.to_string()),
            ("t2".to_owned(), internal.to_string()),
        ])
    })
}

fn expand_type_placeholder(text: &str, type_token: &str) -> String {
    text.replace("<t>", type_token)
}

fn expand_type_argument_doc(
    doc: &str,
    arguments: &BTreeMap<String, String>,
    symbols: &SymbolIndex,
) -> String {
    let mut expanded = doc.to_owned();
    for (name, value) in arguments {
        for name in [name.to_owned(), name.to_uppercase()] {
            for placeholder in [
                format!("&lt;{name}&gt;"),
                format!("&lt;{name}>"),
                format!("\\<{name}\\>"),
                format!("\\<{name}>"),
                format!("<{name}>"),
            ] {
                expanded = expanded.replace(&placeholder, value);
            }
        }
    }
    rewrite_internal_markdown_links(&expanded, arguments.get("t").map(String::as_str), symbols)
}

fn build_description(doc: &str, notes: &[RawNoteDoc]) -> Option<String> {
    let paragraphs = iter::once(doc.trim().to_string())
        .chain(notes.iter().map(format_note))
        .filter(|paragraph| !paragraph.is_empty())
        .collect::<Vec<_>>();
    (!paragraphs.is_empty()).then(|| paragraphs.join("\n\n"))
}

// NVIDIA's notes often start "Note that", which needs no label of its own.
fn format_note(note: &RawNoteDoc) -> String {
    let doc = note.doc.trim();
    let mut label = note.kind.trim().to_string();
    if let Some(first) = label.get_mut(..1) {
        first.make_ascii_uppercase();
    }
    if label.is_empty() || doc.is_empty() || doc.starts_with(&label) {
        doc.to_string()
    } else {
        format!("{label}: {doc}")
    }
}

fn build_item_doc(description: Option<&str>, see_also: &[ReferenceDoc]) -> Option<String> {
    let paragraphs = description
        .into_iter()
        .map(str::to_string)
        .chain(see_also_line(see_also))
        .collect::<Vec<_>>();
    (!paragraphs.is_empty()).then(|| paragraphs.join("\n\n"))
}

const CPP_API_SUFFIX: &str = "C++ API";

// A reference such as `::cudaMallocHost (C++ API)` names `cudaMallocHost` and the suffix `C++ API`.
fn split_reference_name(name: &str) -> (&str, &str) {
    let name = name.trim().trim_start_matches("::");
    let (symbol, suffix) = name.split_once(" (").map_or((name, ""), |(symbol, rest)| {
        (symbol, rest.strip_suffix(')').unwrap_or(rest))
    });
    (symbol.strip_suffix("()").unwrap_or(symbol), suffix)
}

// Names that resolve become links when the doc text is normalized, so references are written as code or as NVIDIA's links.
// The bindings are the C API, so a C++ overload keeps NVIDIA's link, under a plain label that no later pass links.
fn see_also_line(see_also: &[ReferenceDoc]) -> Option<String> {
    let references = see_also
        .iter()
        .filter_map(|reference| {
            let (symbol, suffix) = split_reference_name(&reference.name);
            if symbol.is_empty() {
                return None;
            }

            let code = if is_rust_doc_symbol(symbol) {
                format!("`{symbol}`")
            } else {
                symbol.to_string()
            };
            let (label, trailing) = match suffix {
                "" => (code, String::new()),
                CPP_API_SUFFIX => (format!("{symbol} ({suffix})"), String::new()),
                _ => (code, format!(" ({suffix})")),
            };
            Some(reference.uri.as_ref().map_or_else(
                || format!("{label}{trailing}"),
                |uri| format!("[{label}]({uri}){trailing}"),
            ))
        })
        .collect::<Vec<_>>();
    (!references.is_empty()).then(|| format!("See also: {}.", references.join(", ")))
}

fn build_return_value_doc(return_value: Option<RawReturnValueDoc>) -> Option<ReturnValueDoc> {
    let return_value = return_value?;
    let doc = return_value.doc.trim();
    let doc = (!doc.is_empty()).then(|| doc.to_string());

    let variants = return_value
        .variants
        .into_iter()
        .map(|(name, entry)| ReturnVariantDoc {
            name,
            doc: entry.doc.trim().to_string(),
            uri: entry.uri,
        })
        .collect::<Vec<_>>();

    (doc.is_some() || !variants.is_empty()).then_some(ReturnValueDoc {
        kind: return_value.kind,
        type_name: return_value.type_name,
        doc,
        variants,
    })
}

struct BindingDocumenter<'a> {
    docs: &'a DocDatabase,
    symbols: &'a SymbolIndex,
    comments_only: bool,
}

impl BindingDocumenter<'_> {
    fn bitfield_accessor_doc(&self, owner: &str, function: &ImplItemFn) -> Option<String> {
        if !self.symbols.bitfield_records.contains(owner) {
            return None;
        }

        let name = function.sig.ident.to_string();
        if name.starts_with("new_bitfield_") {
            return Some("Constructs packed native bitfield storage from the supplied field values. Only the bits assigned to each field are stored; remaining bits are zero.".to_owned());
        }

        let raw = name.ends_with("_raw");
        let field = name.strip_suffix("_raw").unwrap_or(&name);
        let setter = field.starts_with("set_");
        let field = field.strip_prefix("set_").unwrap_or(field);
        let native = self.docs.find_member_doc(owner, field, self.symbols)?;
        let mut doc = if setter {
            format!(
                "Writes the `{field}` bitfield. Only the low bits that fit in the field are stored.\n\n{native}"
            )
        } else if raw {
            format!("Reads the `{field}` bitfield through a raw pointer.\n\n{native}")
        } else {
            return None;
        };
        if raw && matches!(function.sig.safety, syn::Safety::Unsafe(_)) {
            doc.push_str("\n\n# Safety\n\n`this` must address a live native record whose bitfield storage is initialized. ");
            doc.push_str(if setter {
                "The bytes containing the field must be writable and exclusively accessible during the call."
            } else {
                "The bytes containing the field must remain readable and must not be modified concurrently during the call."
            });
        }
        Some(doc)
    }

    fn update_deprecated_attr(&self, attrs: &mut Vec<Attribute>, deprecated: bool) {
        if self.comments_only {
            return;
        }

        // bindgen copies deprecation from the C headers, so the docs can add it but their silence never removes it.
        if deprecated && !attrs.iter().any(|attr| attr.path().is_ident("deprecated")) {
            attrs.insert(0, syn::parse_quote!(#[deprecated]));
        }
    }

    fn update_attrs(&self, attrs: &mut Vec<Attribute>, doc: Option<String>) {
        let Some(doc) = doc else {
            return;
        };

        attrs.retain(|attr| {
            !(attr.path().is_ident("doc") && matches!(&attr.meta, syn::Meta::NameValue(_)))
        });

        for line in normalize_doc_text(&doc, self.symbols).lines().rev() {
            let line = line.trim_end();
            let line = if line.trim().is_empty() {
                String::new()
            } else {
                format!(" {line}")
            };
            attrs.insert(0, syn::parse_quote!(#[doc = #line]));
        }
    }

    fn document_item(&self, ident: &syn::Ident, attrs: &mut Vec<Attribute>) {
        let deprecated = self.docs.find_deprecated(&ident.to_string(), self.symbols);
        self.update_deprecated_attr(attrs, deprecated);
        self.update_attrs(
            attrs,
            self.docs.find_item_doc(&ident.to_string(), self.symbols),
        );
    }

    // bindgen emits each enumerator of a newtype enum, and each duplicate discriminant of a Rust enum, as an associated const of the enum.
    fn document_enumerator(&self, owner: &str, constant: &mut ImplItemConst) {
        let name = constant.ident.to_string();
        let deprecated = self.docs.find_member_deprecated(owner, &name, self.symbols);
        self.update_deprecated_attr(&mut constant.attrs, deprecated);
        let doc = self
            .docs
            .find_member_doc(owner, &name, self.symbols)
            .map(ToOwned::to_owned)
            .or_else(|| self.docs.find_item_doc(&name, self.symbols));
        self.update_attrs(&mut constant.attrs, doc);
        if !constant
            .attrs
            .iter()
            .any(|attr| attr.path().is_ident("doc"))
            && let syn::Expr::Path(value) = &constant.expr
            && value.path.segments.len() == 2
        {
            let mut segments = value.path.segments.iter();
            if let (Some(owner), Some(variant)) = (segments.next(), segments.next())
                && self
                    .symbols
                    .contains_variant_path(&owner.ident.to_string(), &variant.ident.to_string())
            {
                self.update_attrs(
                    &mut constant.attrs,
                    Some(format!("Alias for `{}::{}`.", owner.ident, variant.ident)),
                );
            }
        }
    }

    fn document_field(&self, parent: &str, index: usize, field: &mut Field) {
        let name = field
            .ident
            .as_ref()
            .map_or_else(|| index.to_string(), ToString::to_string);

        let deprecated = self
            .docs
            .find_member_deprecated(parent, &name, self.symbols);
        self.update_deprecated_attr(&mut field.attrs, deprecated);
        let has_docs = field.attrs.iter().any(|attr| attr.path().is_ident("doc"));
        self.update_attrs(
            &mut field.attrs,
            self.docs
                .find_member_doc(parent, &name, self.symbols)
                .map(ToOwned::to_owned)
                .or_else(|| {
                    if name.starts_with("_bitfield_align_") {
                        Some("Zero-length marker used by bindgen to preserve native bitfield alignment.".to_owned())
                    } else if has_docs {
                        None
                    } else if name.starts_with("__bindgen_padding_") {
                        Some(
                            "Padding inserted by bindgen to preserve the native ABI layout."
                                .to_owned(),
                        )
                    } else if name == "reserved"
                        || name.starts_with("reserved") && matches!(&field.ty, syn::Type::Array(_))
                    {
                        Some("Reserved storage in the native ABI.".to_owned())
                    } else if name == "_internal_padding" {
                        Some("Internal padding in the native ABI layout.".to_owned())
                    } else if name == "_oversize" {
                        Some("Storage that fixes the native union's ABI size.".to_owned())
                    } else if name == "bindgen_union_field" {
                        Some("Backing storage shared by the members of this bindgen-emulated C union.".to_owned())
                    } else if name.starts_with("_bitfield_") {
                        Some("Packed storage for native C bitfields. Use the generated accessors to read or update individual fields.".to_owned())
                    } else if name.starts_with("__bindgen_anon_")
                        && let syn::Type::Path(path) = &field.ty
                        && let Some(target) = path.path.get_ident()
                    {
                        Some(format!(
                            "Anonymous native member. See `{target}` for its fields."
                        ))
                    } else {
                        None
                    }
                }),
        );
    }

    fn document_foreign_fn(&self, item: &mut ForeignItemFn) {
        let name = item.sig.ident.to_string();
        let deprecated = self.docs.find_deprecated(&name, self.symbols);
        let doc = self
            .docs
            .find_entry(&name, self.symbols)
            .filter(|entry| !entry.supplemental)
            .and_then(|entry| self.build_foreign_fn_doc(entry, item))
            .or_else(|| {
                binding_name_candidates(&name)
                    .into_iter()
                    .find_map(|candidate| {
                        let (entry, arguments) = self.docs.find_placeholder_entry(&candidate)?;
                        let doc = self.build_foreign_fn_doc(entry, item)?;
                        Some(expand_type_argument_doc(&doc, &arguments, self.symbols))
                    })
            })
            .or_else(|| {
                self.docs
                    .find_entry(&name, self.symbols)
                    .and_then(|entry| self.build_foreign_fn_doc(entry, item))
            })
            .or_else(|| self.docs.find_item_doc(&name, self.symbols));
        self.update_deprecated_attr(&mut item.attrs, deprecated);
        self.update_attrs(&mut item.attrs, doc);
    }

    fn build_foreign_fn_doc(&self, entry: &DocEntry, item: &ForeignItemFn) -> Option<String> {
        let mut sections = Vec::new();

        if let Some(doc) = &entry.description {
            sections.push(doc.clone());
        }

        let parameter_lines = item
            .sig
            .inputs
            .iter()
            .filter_map(|arg| match arg {
                syn::FnArg::Typed(arg) => match arg.pat.as_ref() {
                    syn::Pat::Ident(ident) => entry
                        .parameters
                        .get(&ident.ident.to_string())
                        .or_else(|| {
                            ident
                                .ident
                                .to_string()
                                .strip_suffix('_')
                                .and_then(|name| entry.parameters.get(name))
                        })
                        .map(|doc| format!("- `{}`: {}", ident.ident, doc)),
                    _ => None,
                },
                syn::FnArg::Receiver(_) => None,
            })
            .collect::<Vec<_>>();
        if !parameter_lines.is_empty() {
            sections.push(format!("# Parameters\n\n{}", parameter_lines.join("\n")));
        }

        let return_value_lines =
            build_return_value_lines(entry.return_value.as_ref(), self.symbols);
        if !return_value_lines.is_empty() {
            sections.push(format!(
                "# Return value\n\n{}",
                return_value_lines.join("\n")
            ));
        }

        if let Some(line) = see_also_line(&entry.see_also) {
            sections.push(line);
        }

        (!sections.is_empty()).then(|| sections.join("\n\n"))
    }
}

fn build_return_value_lines(
    return_value: Option<&ReturnValueDoc>,
    symbols: &SymbolIndex,
) -> Vec<String> {
    let Some(return_value) = return_value else {
        return Vec::new();
    };

    let variant_lines = return_value.variants.iter().map(|variant| {
        let label = format_return_value_label(return_value, variant, symbols);
        match (label.is_empty(), variant.doc.is_empty()) {
            (true, _) => format!("- {}", variant.doc),
            (false, true) => format!("- {label}"),
            (false, false) => format!("- {label}: {}", variant.doc),
        }
    });
    let mut lines = return_value.doc.iter().cloned().collect::<Vec<_>>();
    let variant_lines = variant_lines.collect::<Vec<_>>();
    if !lines.is_empty() && !variant_lines.is_empty() {
        lines.push(String::new());
    }

    lines.extend(variant_lines);
    lines
}

fn format_return_value_label(
    return_value: &ReturnValueDoc,
    variant: &ReturnVariantDoc,
    symbols: &SymbolIndex,
) -> String {
    let name = variant.name.trim();
    if name.is_empty() {
        return String::new();
    }

    if return_value.kind == "enum" && !return_value.type_name.trim().is_empty() {
        let type_name = return_value.type_name.trim();
        if symbols.contains_name(type_name) && symbols.contains_variant_path(type_name, name) {
            return format!("[`{type_name}::{name}`]");
        }
    }

    doc_link(name, symbols).unwrap_or_else(|| {
        variant
            .uri
            .as_ref()
            .map_or_else(|| format!("`{name}`"), |uri| format!("[`{name}`]({uri})"))
    })
}

impl VisitMut for BindingDocumenter<'_> {
    fn visit_item_impl_mut(&mut self, item: &mut ItemImpl) {
        if item.trait_.is_none()
            && let syn::Type::Path(path) = item.self_ty.as_ref()
            && let Some(segment) = path.path.segments.last()
        {
            let owner = segment.ident.to_string();
            for member in &mut item.items {
                match member {
                    ImplItem::Fn(function) => {
                        let doc = self
                            .docs
                            .find_member_doc(&owner, &function.sig.ident.to_string(), self.symbols)
                            .map(ToOwned::to_owned)
                            .or_else(|| self.bitfield_accessor_doc(&owner, function));
                        self.update_attrs(&mut function.attrs, doc);
                    }
                    ImplItem::Const(constant) => self.document_enumerator(&owner, constant),
                    _ => {}
                }
            }
        }

        visit_mut::visit_item_impl_mut(self, item);
    }

    fn visit_item_const_mut(&mut self, item: &mut ItemConst) {
        self.document_item(&item.ident, &mut item.attrs);
        visit_mut::visit_item_const_mut(self, item);
    }

    fn visit_item_enum_mut(&mut self, item: &mut ItemEnum) {
        let item_name = item.ident.to_string();
        self.document_item(&item.ident, &mut item.attrs);

        for variant in &mut item.variants {
            let member_name = variant.ident.to_string();
            let deprecated =
                self.docs
                    .find_member_deprecated(&item_name, &member_name, self.symbols);
            self.update_deprecated_attr(&mut variant.attrs, deprecated);
            self.update_attrs(
                &mut variant.attrs,
                self.docs
                    .find_member_doc(&item_name, &member_name, self.symbols)
                    .map(ToOwned::to_owned),
            );
        }
    }

    fn visit_item_struct_mut(&mut self, item: &mut ItemStruct) {
        let item_name = item.ident.to_string();
        self.document_item(&item.ident, &mut item.attrs);

        for (index, field) in item.fields.iter_mut().enumerate() {
            self.document_field(&item_name, index, field);
        }

        visit_mut::visit_item_struct_mut(self, item);
    }

    fn visit_item_union_mut(&mut self, item: &mut ItemUnion) {
        let item_name = item.ident.to_string();
        self.document_item(&item.ident, &mut item.attrs);

        for (index, field) in item.fields.named.iter_mut().enumerate() {
            self.document_field(&item_name, index, field);
        }

        visit_mut::visit_item_union_mut(self, item);
    }

    fn visit_item_type_mut(&mut self, item: &mut ItemType) {
        self.document_item(&item.ident, &mut item.attrs);
        visit_mut::visit_item_type_mut(self, item);
    }

    fn visit_item_static_mut(&mut self, item: &mut ItemStatic) {
        self.document_item(&item.ident, &mut item.attrs);
        visit_mut::visit_item_static_mut(self, item);
    }

    fn visit_foreign_item_fn_mut(&mut self, item: &mut ForeignItemFn) {
        self.document_foreign_fn(item);
        visit_mut::visit_foreign_item_fn_mut(self, item);
    }

    fn visit_variant_mut(&mut self, _item: &mut Variant) {}

    // bindgen copies a native comment onto `pub use self::name_enum as name;`, which takes the item's doc instead.
    fn visit_item_use_mut(&mut self, item: &mut ItemUse) {
        let has_doc = item.attrs.iter().any(|attr| attr.path().is_ident("doc"));
        let syn::UseTree::Path(path) = &item.tree else {
            return;
        };
        let syn::UseTree::Rename(rename) = path.tree.as_ref() else {
            return;
        };
        if has_doc && path.ident == "self" {
            let doc = self
                .docs
                .find_item_doc(&rename.rename.to_string(), self.symbols);
            self.update_attrs(&mut item.attrs, doc);
        }
    }
}

fn normalize_doc_text(doc: &str, symbols: &SymbolIndex) -> String {
    let doc = doc.replace("\r\n", "\n");
    let doc = doc
        .trim_start()
        .strip_prefix("!<")
        .map_or(doc.as_str(), str::trim_start);
    rewrite_non_math_doc_text(doc, symbols)
}

fn rewrite_non_math_doc_text(doc: &str, symbols: &SymbolIndex) -> String {
    let mut out = String::with_capacity(doc.len());
    let mut text_buffer = Vec::new();
    let mut in_math_block = false;

    for line in doc.lines() {
        let trimmed = line.trim();
        // A display formula can end a sentence or introduce the next one, as in `$$.` and `$$:`.
        let is_math_delimiter = trimmed
            .strip_prefix("$$")
            .is_some_and(|rest| rest.chars().all(|ch| matches!(ch, '.' | ',' | ':' | ';')));

        if in_math_block {
            if let Some(rest) = trimmed.strip_prefix("$$.") {
                flush_line(&mut out, "$$.");
                in_math_block = false;
                if !rest.trim().is_empty() {
                    text_buffer.push(rest.trim_start());
                }

                continue;
            }

            let line = escape_rustdoc_literal_brackets(line);
            let line = escape_angle_bracket_placeholders(&line);
            flush_line(&mut out, &line);
            if is_math_delimiter {
                in_math_block = false;
            }

            continue;
        }

        if is_math_delimiter {
            flush_rewritten_text(&mut out, &mut text_buffer, symbols);
            flush_line(&mut out, line);
            in_math_block = true;
            continue;
        }

        text_buffer.push(line);
    }

    flush_rewritten_text(&mut out, &mut text_buffer, symbols);
    out
}

fn flush_rewritten_text(out: &mut String, text_buffer: &mut Vec<&str>, symbols: &SymbolIndex) {
    if text_buffer.is_empty() {
        return;
    }

    let text = text_buffer.join("\n");
    let text = escape_code_fence_brackets(&text);
    let text = link_simple_use_replacement_lines(&text, symbols);
    let text = normalize_emphasized_identifiers(&text, symbols);
    let text = map_outside_code(&text, code_doxygen_references);
    let text = rewrite_backticked_symbols(&text, symbols);
    let text = rewrite_internal_markdown_links(&text, None, symbols);
    let text = rewrite_external_code_symbol_links(&text, symbols);
    let text = demote_unresolved_qualified_links(&text, symbols);
    let text = fold_wildcard_calls(&text);
    let text = map_outside_code(&text, |prose| {
        escape_angle_bracket_placeholders(&escape_rustdoc_literal_brackets(prose))
    });
    if !out.is_empty() && !text.is_empty() {
        out.push('\n');
    }

    out.push_str(&text);
    text_buffer.clear();
}

fn normalize_emphasized_identifiers(text: &str, symbols: &SymbolIndex) -> String {
    text.lines()
        .map(|line| normalize_emphasized_identifiers_in_line(line, symbols))
        .collect::<Vec<_>>()
        .join("\n")
}

fn normalize_emphasized_identifiers_in_line(line: &str, symbols: &SymbolIndex) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;

    while let Some(start) = rest.find('*') {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + 1..];
        if after_start.starts_with(' ') {
            out.push('*');
            rest = after_start;
            continue;
        }

        let Some(end) = after_start.find('*') else {
            out.push('*');
            out.push_str(after_start);
            return out;
        };

        let content = &after_start[..end];
        if let Some(replacement) = normalize_emphasized_identifier(content, symbols) {
            out.push_str(&replacement);
        } else {
            out.push('*');
            out.push_str(content);
            out.push('*');
        }

        rest = &after_start[end + 1..];
    }

    out.push_str(rest);
    out
}

fn normalize_emphasized_identifier(content: &str, symbols: &SymbolIndex) -> Option<String> {
    let content = content.trim();
    if content.len() == 1 {
        return None;
    }

    let symbol = content.strip_suffix("()").unwrap_or(content);
    if !is_rust_doc_symbol(symbol) {
        return None;
    }

    Some(doc_link(symbol, symbols).unwrap_or_else(|| format!("`{content}`")))
}

fn escape_code_fence_brackets(text: &str) -> String {
    let mut in_fence = false;
    text.lines()
        .map(|line| {
            let trimmed = line.trim_start();
            if trimmed.starts_with("```") {
                in_fence = !in_fence;
                return line.to_string();
            }
            if in_fence {
                escape_rustdoc_literal_brackets(line)
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn link_simple_use_replacement_lines(text: &str, symbols: &SymbolIndex) -> String {
    let mut out = String::with_capacity(text.len());

    for (line_index, line) in text.lines().enumerate() {
        if line_index > 0 {
            out.push('\n');
        }

        let trimmed = line.trim_start();
        let Some(replacement) = trimmed.strip_prefix("use ") else {
            out.push_str(line);
            continue;
        };

        let symbol = replacement.trim().trim_end_matches('.');
        let Some(link) = doc_link(symbol, symbols) else {
            out.push_str(line);
            continue;
        };

        let indent_len = line.len() - trimmed.len();
        out.push_str(&line[..indent_len]);
        out.push_str("use ");
        out.push_str(&link);
        out.push('.');
    }

    out
}

fn flush_line(out: &mut String, line: &str) {
    if !out.is_empty() {
        out.push('\n');
    }

    out.push_str(line);
}

// NVIDIA names a family of functions as a link followed by `*()`, as in `cudaMemcpy*()`, which reads as one name.
fn fold_wildcard_calls(text: &str) -> String {
    const WILDCARD: &str = "\\*()";
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(index) = rest.find(WILDCARD) {
        let before = &rest[..index];
        if let Some((start, label, target)) = trailing_code_link(before) {
            out.push_str(&before[..start]);
            out.push_str("[`");
            out.push_str(label);
            out.push_str("*()`](");
            out.push_str(target);
            out.push(')');
        } else {
            out.push_str(before);
            out.push_str(WILDCARD);
        }

        rest = &rest[index + WILDCARD.len()..];
    }

    out.push_str(rest);
    out
}

// Finds a link such as [`name`] or [`name`](target) at the end of `text`, and returns where it starts, its name, and its target.
fn trailing_code_link(text: &str) -> Option<(usize, &str, &str)> {
    let (head, target) = match text.strip_suffix(')') {
        Some(head) => {
            let open = head.rfind("](")?;
            (&head[..=open], Some(&head[open + 2..]))
        }
        None => (text, None),
    };
    let head = head.strip_suffix("`]")?;
    let start = head.rfind("[`")?;
    let label = &head[start + 2..];
    if label.is_empty()
        || !label
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
    {
        return None;
    }

    Some((start, label, target.unwrap_or(label)))
}

fn demote_unresolved_qualified_links(text: &str, symbols: &SymbolIndex) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(start) = rest.find("[`") {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + 2..];
        let Some(end) = after_start.find("`]") else {
            out.push_str("[`");
            out.push_str(after_start);
            return out;
        };

        let symbol = &after_start[..end];
        if after_start[end + 2..].starts_with('(') {
            out.push_str("[`");
            out.push_str(symbol);
            out.push_str("`]");
            rest = &after_start[end + 2..];
            continue;
        }

        if let Some(link) = doc_link(symbol, symbols) {
            out.push_str(&link);
        } else if let Some((owner, _)) = symbol.split_once("::")
            && symbols
                .alias_target(owner)
                .is_some_and(|target| !symbols.contains_name(target))
        {
            // The alias names a type defined elsewhere, whose variants this file cannot check.
            // A local target's variants are known, so a member not among them is no link.

            out.push_str("[`");
            out.push_str(symbol);
            out.push_str("`]");
        } else {
            out.push('`');
            out.push_str(symbol);
            out.push('`');
        }

        rest = &after_start[end + 2..];
    }

    out.push_str(rest);
    out
}

// NVIDIA's pages keep Doxygen references that did not resolve, such as `::cudaIpcMemHandle`.
// As code, they link to the binding when one exists.
fn code_doxygen_references(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("::") {
        let (before, after) = rest.split_at(start);
        out.push_str(before);
        let name = &after[2..];
        let segment_length = |text: &str| {
            text.find(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
                .unwrap_or(text.len())
        };
        // A member chain such as `::CUmemPoolProps::CUmemLocation::type` is one reference.
        let mut name_length = segment_length(name);
        while let Some(next) = name[name_length..].strip_prefix("::")
            && next.starts_with(|ch: char| ch.is_ascii_alphabetic() || ch == '_')
        {
            name_length += 2 + segment_length(next);
        }

        let starts_reference = before
            .chars()
            .next_back()
            .is_none_or(|ch| ch.is_whitespace() || matches!(ch, '(' | ',' | '['));
        let is_name = name
            .chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_alphabetic() || ch == '_');
        if starts_reference && is_name {
            let parentheses = if name[name_length..].starts_with("()") {
                2
            } else {
                0
            };
            out.push('`');
            out.push_str(&name[..name_length + parentheses]);
            out.push('`');
            rest = &name[name_length + parentheses..];
        } else {
            out.push_str("::");
            rest = name;
        }
    }

    out.push_str(rest);
    out
}

// Applies `rewrite` to the text outside fenced code blocks and inline code spans, where rustdoc shows escapes such as `&lt;` and `\[` literally.
fn map_outside_code(text: &str, rewrite: impl Fn(&str) -> String) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prose = String::new();
    let mut in_fence = false;
    for line in text.split_inclusive('\n') {
        let fence = line.trim_start().starts_with("```");
        // A code span ends with its paragraph.
        if in_fence || fence || line.trim().is_empty() {
            out.push_str(&map_outside_code_spans(&prose, &rewrite));
            prose.clear();
            out.push_str(line);
            if fence {
                in_fence = !in_fence;
            }
        } else {
            prose.push_str(line);
        }
    }

    out.push_str(&map_outside_code_spans(&prose, &rewrite));
    out
}

// A code span opens with a run of backticks and closes at the next run of the same length; an unclosed run is literal text.
fn map_outside_code_spans(text: &str, rewrite: &impl Fn(&str) -> String) -> String {
    let run_length = |from: usize| text[from..].len() - text[from..].trim_start_matches('`').len();
    let mut out = String::with_capacity(text.len());
    let mut prose_start = 0;
    let mut index = 0;
    while let Some(offset) = text[index..].find('`') {
        let start = index + offset;
        let run = run_length(start);
        let mut search = start + run;
        let mut close = None;
        while let Some(offset) = text[search..].find('`') {
            let position = search + offset;
            let length = run_length(position);
            if length == run {
                close = Some(position);
                break;
            }

            search = position + length;
        }

        let Some(close) = close else {
            index = start + run;
            continue;
        };
        out.push_str(&rewrite(&text[prose_start..start]));
        out.push_str(&text[start..close + run]);
        prose_start = close + run;
        index = prose_start;
    }

    out.push_str(&rewrite(&text[prose_start..]));
    out
}

fn escape_rustdoc_literal_brackets(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(start) = rest.find('[') {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + 1..];

        let Some(end_label) = after_start.find(']') else {
            out.push('[');
            out.push_str(after_start);
            return out;
        };

        let label = &after_start[..end_label];
        let after_label = &after_start[end_label + 1..];
        if out.ends_with('\\')
            || is_markdown_link_target(after_label)
            || !is_literal_bracket_label(label)
        {
            out.push('[');
            out.push_str(label);
            out.push(']');
        } else {
            out.push_str("\\[");
            out.push_str(label);
            out.push_str("\\]");
        }

        rest = after_label;
    }

    out.push_str(rest);
    out
}

fn is_markdown_link_target(text: &str) -> bool {
    text.starts_with('(')
}

fn is_literal_bracket_label(label: &str) -> bool {
    !label.is_empty() && !label.contains('`')
}

fn escape_angle_bracket_placeholders(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(start) = rest.find('<') {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + 1..];
        if after_start.starts_with("http://") || after_start.starts_with("https://") {
            out.push('<');
            if let Some(end) = after_start.find('>') {
                out.push_str(&after_start[..=end]);
                rest = &after_start[end + 1..];
            } else {
                out.push_str(after_start);
                return out;
            }
        } else {
            out.push_str("&lt;");
            rest = after_start;
        }
    }

    out.push_str(rest);

    out
}

fn rewrite_backticked_symbols(text: &str, symbols: &SymbolIndex) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(start) = rest.find('`') {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + 1..];
        let Some(end) = after_start.find('`') else {
            out.push('`');
            out.push_str(after_start);
            return out;
        };

        let content = &after_start[..end];
        let already_linked = out.ends_with('[') && after_start[end + 1..].starts_with(']');
        if already_linked {
            out.push('`');
            out.push_str(content);
            out.push('`');
        } else if let Some(link) = rewrite_backticked_symbol(content, symbols) {
            out.push_str(&link);
        } else {
            out.push('`');
            out.push_str(content);
            out.push('`');
        }

        rest = &after_start[end + 1..];
    }

    out.push_str(rest);
    out
}

fn rewrite_backticked_symbol(content: &str, symbols: &SymbolIndex) -> Option<String> {
    let symbol = content
        .trim()
        .strip_suffix("()")
        .unwrap_or_else(|| content.trim());
    if matches!(symbol, "size_t") {
        return None;
    }
    doc_link(symbol, symbols)
}

fn rewrite_internal_markdown_links(
    text: &str,
    type_token: Option<&str>,
    symbols: &SymbolIndex,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(start) = rest.find('[') {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + 1..];

        let Some(end_label) = after_start.find(']') else {
            out.push('[');
            out.push_str(after_start);
            return out;
        };
        // An unclosed bracket, as in the range `[0, 2048)`, opens no label; the scan resumes at the next one.
        if after_start[..end_label].contains('[') {
            out.push('[');
            rest = after_start;
            continue;
        }

        let after_label = &after_start[end_label + 1..];
        if let Some(after_ref_start) = after_label.strip_prefix('[')
            && let Some(end_ref) = after_ref_start.find("](")
        {
            let after_target_start = &after_ref_start[end_ref + 2..];
            if let Some(end_target) = after_target_start.find(')') {
                let label = &after_start[..end_label];
                let target = &after_target_start[..end_target];
                out.push_str("[`");
                out.push('[');
                out.push_str(label);
                out.push_str("](");
                out.push_str(target);
                out.push(')');
                rest = &after_target_start[end_target + 1..];
                continue;
            }
        }

        let Some(after_bracket) = after_label.strip_prefix('(') else {
            out.push('[');
            rest = after_start;
            continue;
        };
        let Some(end_target) = after_bracket.find(')') else {
            out.push('[');
            rest = after_start;
            continue;
        };

        let label = &after_start[..end_label];
        let target = &after_bracket[..end_target];
        if target.starts_with("super::") || target.starts_with("crate::") {
            // An earlier pass linked an item of another module.
            out.push('[');
            out.push_str(label);
            out.push_str("](");
            out.push_str(target);
            out.push(')');
        } else if let Some(link) = rewrite_internal_doc_link(label, target, type_token, symbols) {
            out.push_str(&link);
        } else if is_external_markdown_target(target)
            && let Some(link) = rewrite_symbol_markdown_link(label, type_token, symbols)
        {
            out.push_str(&link);
        } else if !is_external_markdown_target(target) {
            out.push_str(&format_markdown_label_as_text(label, type_token, symbols));
            out.push('(');
            out.push_str(target);
            out.push(')');
        } else {
            out.push('[');
            out.push_str(label);
            out.push_str("](");
            out.push_str(target);
            out.push(')');
        }

        rest = &after_bracket[end_target + 1..];
    }

    out.push_str(rest);
    out
}

fn is_external_markdown_target(target: &str) -> bool {
    target.starts_with("http://") || target.starts_with("https://")
}

fn rewrite_external_code_symbol_links(text: &str, symbols: &SymbolIndex) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(start) = rest.find("[`") {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + 2..];
        let Some(end_label) = after_start.find("`]") else {
            out.push_str("[`");
            rest = after_start;
            continue;
        };

        let label = &after_start[..end_label];
        let after_label = &after_start[end_label + 2..];
        let Some(after_target_start) = after_label.strip_prefix('(') else {
            out.push_str("[`");
            out.push_str(label);
            out.push_str("`]");
            rest = after_label;
            continue;
        };

        let Some(end_target) = after_target_start.find(')') else {
            out.push_str("[`");
            out.push_str(after_start);
            return out;
        };

        let target = &after_target_start[..end_target];
        if is_external_markdown_target(target)
            && let Some(link) = doc_link(label.strip_suffix("()").unwrap_or(label), symbols)
        {
            out.push_str(&link);
        } else {
            out.push_str("[`");
            out.push_str(label);
            out.push_str("`](");
            out.push_str(target);
            out.push(')');
        }

        rest = &after_target_start[end_target + 1..];
    }

    out.push_str(rest);
    out
}

fn rewrite_symbol_markdown_link(
    label: &str,
    type_token: Option<&str>,
    symbols: &SymbolIndex,
) -> Option<String> {
    let mut label = unescape_markdown(label).trim().to_string();
    if let Some(type_token) = type_token {
        label = expand_type_placeholder(&label, type_token);
    }

    let bare_label = label.trim_matches('`');
    doc_link(bare_label.strip_suffix("()").unwrap_or(bare_label), symbols)
}

fn format_markdown_label_as_text(
    label: &str,
    type_token: Option<&str>,
    symbols: &SymbolIndex,
) -> String {
    let mut label = unescape_markdown(label).trim().to_string();
    if let Some(type_token) = type_token {
        label = expand_type_placeholder(&label, type_token);
    }

    let bare_label = label.trim_matches('`');
    if let Some((symbol, _)) =
        resolve_doc_target(bare_label.strip_suffix("()").unwrap_or(bare_label), symbols)
    {
        return format!("`{symbol}`");
    }

    label
}

fn rewrite_internal_doc_link(
    label: &str,
    target: &str,
    type_token: Option<&str>,
    symbols: &SymbolIndex,
) -> Option<String> {
    if !target.starts_with('#') {
        return None;
    }

    let mut label = unescape_markdown(label).trim().to_string();
    if let Some(type_token) = type_token {
        label = expand_type_placeholder(&label, type_token);
    }

    doc_link(label.strip_suffix("()").unwrap_or(&label), symbols)
}

// Returns the resolved symbol and, when another module holds it, the path to that module.
fn resolve_doc_target<'a>(
    symbol: &str,
    symbols: &'a SymbolIndex,
) -> Option<(String, Option<&'a str>)> {
    resolve_doc_symbol(symbol, symbols)
        .map(|resolved| (resolved, None))
        .or_else(|| {
            symbols.outer.iter().find_map(|(path, outer)| {
                resolve_doc_symbol(symbol, outer).map(|resolved| (resolved, Some(path.as_str())))
            })
        })
        .or_else(|| {
            symbols
                .enumerator_paths
                .get(symbol)
                .map(|path| (path.clone(), None))
        })
}

fn doc_link(symbol: &str, symbols: &SymbolIndex) -> Option<String> {
    let Some((resolved, path)) = resolve_doc_target(symbol, symbols) else {
        return field_link(symbol, symbols);
    };
    Some(path.map_or_else(
        || format!("[`{resolved}`]"),
        |path| format!("[`{resolved}`]({path}::{resolved})"),
    ))
}

// NVIDIA names a field through the C type, as in `CUmemLocation::type`.
// The link keeps that name and points at the field of the structure the type names, which bindgen calls `CUmemLocation_st::type_`.
fn field_link(symbol: &str, symbols: &SymbolIndex) -> Option<String> {
    let (owner, field) = symbol.split_once("::")?;
    if field.contains("::") || !is_rust_doc_symbol(owner) {
        return None;
    }

    let record = symbols.resolve_alias_chain(owner);
    iter::once(("", symbols))
        .chain(
            symbols
                .outer
                .iter()
                .map(|(path, outer)| (path.as_str(), outer)),
        )
        .find_map(|(path, index)| {
            let fields = index.fields.get(&record)?;
            let field = [field.to_string(), format!("{field}_")]
                .into_iter()
                .find(|name| fields.contains(name))?;
            let prefix = if path.is_empty() {
                String::new()
            } else {
                format!("{path}::")
            };
            Some(format!("[`{symbol}`]({prefix}{record}::{field})"))
        })
}

fn resolve_doc_symbol(symbol: &str, symbols: &SymbolIndex) -> Option<String> {
    if !is_rust_doc_symbol(symbol) {
        return None;
    }

    doc_symbol_candidates(symbol)
        .into_iter()
        .find_map(|candidate| {
            if let Some((owner, variant)) = candidate.split_once("::") {
                if symbols.contains_name(owner) && symbols.contains_variant_path(owner, variant) {
                    return Some(candidate);
                }

                // A constant of an enum is no item of the module, so only a module item stands for the qualified name.
                if symbols.contains_name(variant) && !symbols.variant_owners.contains_key(variant) {
                    return Some(variant.to_string());
                }
            }

            if let Some(path) = symbols.resolve_variant_path(candidate.as_str()) {
                return Some(path);
            }

            if symbols.contains_name(candidate.as_str()) {
                return Some(candidate);
            }
            None
        })
}

fn doc_symbol_candidates(symbol: &str) -> Vec<String> {
    let mut candidates = vec![symbol.to_string()];

    for suffix in ["_v2", "_v3", "_v4", "_64", "_v2_64", "_v3_64", "_v4_64"] {
        candidates.push(format!("{symbol}{suffix}"));
    }

    candidates
}

fn unescape_markdown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut escaped = false;

    for ch in text.chars() {
        if escaped {
            out.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else {
            out.push(ch);
        }
    }

    if escaped {
        out.push('\\');
    }

    out
}

fn is_rust_doc_symbol(text: &str) -> bool {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return false;
    };

    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }

    chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | ':'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_complex_solver_routines_use_the_documented_group_template() {
        let entries = serde_json::from_str(
            r#"{"cusolverDn<t>orgqr":{"doc":"Forms an orthogonal or unitary matrix from QR reflectors."},"cusolverDn<t>syevd":{"doc":"Solves a symmetric or Hermitian eigenproblem."}}"#,
        )
        .unwrap();
        let docs = DocDatabase::from_entries(entries);
        let symbols = SymbolIndex::default();
        assert_eq!(
            docs.find_item_doc("cusolverDnCungqr", &symbols).as_deref(),
            Some("Forms an orthogonal or unitary matrix from QR reflectors.")
        );
        assert_eq!(
            docs.find_item_doc("cusolverDnZheevd", &symbols).as_deref(),
            Some("Solves a symmetric or Hermitian eigenproblem.")
        );
        assert!(docs.find_item_doc("cusolverDnSungqr", &symbols).is_none());
        assert!(docs.find_item_doc("cusolverDnXheevd", &symbols).is_none());
        assert!(
            docs.find_item_doc("cusolverDnCungqr_bufferSize", &symbols)
                .is_none()
        );
    }

    #[test]
    fn test_primitive_aliases_do_not_inherit_an_unrelated_alias_contract() {
        let entries = serde_json::from_str(
            r#"{"NativeCounter":{"doc":"Counter used for local completion actions."}}"#,
        )
        .unwrap();
        let docs = DocDatabase::from_entries(entries);
        let mut file = parse_file(
            "pub type NativeCounter = u32; pub type NativeResource = u32; pub type NativeEndpoint = u32;",
        )
        .unwrap();
        let symbols = collect_symbols_from_items(&file.items);
        BindingDocumenter {
            docs: &docs,
            symbols: &symbols,
            comments_only: true,
        }
        .visit_file_mut(&mut file);
        let rendered = prettyplease::unparse(&file);
        assert_eq!(
            rendered
                .matches("Counter used for local completion actions.")
                .count(),
            1
        );
        assert!(!rendered.contains("Alias for"));
    }

    #[test]
    fn test_versioned_type_aliases_inherit_the_concrete_representation_comment() {
        let entries =
            serde_json::from_str(r#"{"NativeRecord":{"doc":"Native copy specification."}}"#)
                .unwrap();
        let docs = DocDatabase::from_entries(entries);
        let file = parse_file("pub struct NativeRecord { pub count: u32 } pub type NativeV1 = NativeRecord; pub type Native = NativeV1; pub type CycleA = CycleB; pub type CycleB = CycleA;").unwrap();
        let symbols = collect_symbols_from_items(&file.items);
        assert_eq!(
            docs.find_item_doc("Native", &symbols).as_deref(),
            Some("Native copy specification.")
        );
        assert!(docs.find_item_doc("CycleA", &symbols).is_none());
    }

    #[test]
    fn test_enum_alias_comments_follow_the_actual_constant_expression() {
        let docs = DocDatabase::from_entries(BTreeMap::new());
        let mut file = parse_file("pub enum Mode { New = 1 } impl Mode { pub const OLD: Mode = Mode::New; pub const COUNT: u32 = 2; }").unwrap();
        let symbols = collect_symbols_from_items(&file.items);
        BindingDocumenter {
            docs: &docs,
            symbols: &symbols,
            comments_only: true,
        }
        .visit_file_mut(&mut file);
        let rendered = prettyplease::unparse(&file);
        assert!(rendered.contains("/// Alias for [`Mode::New`]."));
        assert!(!rendered.contains("Alias for `2`"));
    }

    #[test]
    fn test_full_reference_templates_take_precedence_over_short_header_comments() {
        let entries = serde_json::from_str(r#"{"cublasSgemv":{"doc":"GEMV"},"cublas<t>gemv":{"doc":"Computes a matrix-vector product."},"cublasDgemv":{"doc":"Full double-precision matrix-vector contract."}}"#).unwrap();
        let mut docs = DocDatabase::from_entries(entries);
        docs.entries.get_mut("cublasSgemv").unwrap().supplemental = true;
        let mut file =
            parse_file("unsafe extern \"C\" { pub fn cublasSgemv(); pub fn cublasDgemv(); }")
                .unwrap();
        let symbols = collect_symbols_from_items(&file.items);
        BindingDocumenter {
            docs: &docs,
            symbols: &symbols,
            comments_only: true,
        }
        .visit_file_mut(&mut file);
        let rendered = prettyplease::unparse(&file);
        assert!(rendered.contains("Computes a matrix-vector product."));
        assert!(rendered.contains("Full double-precision matrix-vector contract."));
        assert!(!rendered.contains("/// GEMV"));
    }

    #[test]
    fn test_complex_blas_templates_include_parameters_and_return_values() {
        let entries = serde_json::from_str(r#"{"cublas<t>dot":{"doc":"Computes a dot product with <t> elements.","parameters":{"x":{"doc":"Vector passed to cublas<t>dot."}},"return_value":{"kind":"enum","type":"Status","variants":{"SUCCESS":{"doc":"The dot product was computed."}}}}}"#).unwrap();
        let docs = DocDatabase::from_entries(entries);
        let mut file =
            parse_file("unsafe extern \"C\" { pub fn cublasCdotc_v2_64(x: *const u8) -> u32; }")
                .unwrap();
        let symbols = collect_symbols_from_items(&file.items);
        BindingDocumenter {
            docs: &docs,
            symbols: &symbols,
            comments_only: true,
        }
        .visit_file_mut(&mut file);
        let rendered = prettyplease::unparse(&file);
        assert!(rendered.contains("Computes a dot product with C elements."));
        assert!(rendered.contains("# Parameters"));
        assert!(rendered.contains("Vector passed to cublasCdot."));
        assert!(rendered.contains("# Return value"));
        assert!(rendered.contains("The dot product was computed."));
        assert!(!binding_name_candidates("cublasSdotc").contains(&"cublasSdot".to_owned()));
    }

    #[test]
    fn test_empty_primary_member_comments_accept_supplements_and_keep_metadata() {
        let mut primary: RawDocEntry = serde_json::from_str(r#"{"members":{"MODE":{"deprecated":true},"TEXT":""},"parameters":{"value":{"doc":""}}}"#).unwrap();
        let supplement = serde_json::from_str(r#"{"members":{"MODE":{"doc":"Deprecated mode."},"TEXT":"Text mode."},"parameters":{"value":{"doc":"Requested value."}}}"#).unwrap();
        primary.fill_missing(supplement);
        let entry = DocEntry::from_raw("cuDocumented", primary);
        assert_eq!(entry.find_member_doc("MODE"), Some("Deprecated mode."));
        assert_eq!(entry.find_member_deprecated("MODE"), Some(true));
        assert_eq!(entry.find_member_doc("TEXT"), Some("Text mode."));
        assert_eq!(entry.parameters["value"], "Requested value.");
    }

    #[test]
    fn test_mixed_precision_function_names_bind_both_native_type_parameters() {
        let entries = serde_json::from_str(r#"{"cusolverDn<t1><t2>gesv":{"doc":"Solves with `<t1>` inputs and &lt;t2> factorization. See `cusolverDn&lt;T1>&lt;T2>gesv_bufferSize`."}}"#).unwrap();
        let docs = DocDatabase::from_entries(entries);
        let symbols = SymbolIndex::default();
        let doc = docs.find_item_doc("cusolverDnZCgesv", &symbols).unwrap();
        assert!(doc.contains("`Z` inputs and C factorization"));
        assert!(doc.contains("cusolverDnZCgesv_bufferSize"));
        assert!(docs.find_item_doc("cusolverDnZgesv", &symbols).is_none());
        assert!(docs.find_item_doc("cusolverDnZCSgesv", &symbols).is_none());
        assert!(match_type_arguments("cublas<t>gemm", "cublasSgemm").is_some());
    }

    #[test]
    fn test_bitfield_setters_keep_field_semantics_and_document_raw_access() {
        let mut file = parse_file("pub struct Record { pub _bitfield_1: [u8; 1] } impl Record { pub fn active(&self) -> u32 { 0 } pub unsafe fn set_active_raw(this: *mut Self, val: u32) {} pub fn new_bitfield_1(active: u32) -> [u8; 1] { [0] } }").unwrap();
        let entries = serde_json::from_str(r#"{"Record":{"members":{"active":{"doc":"Whether activity collection is enabled."}}}}"#).unwrap();
        let docs = DocDatabase::from_entries(entries);
        let symbols = collect_symbols_from_items(&file.items);
        BindingDocumenter {
            docs: &docs,
            symbols: &symbols,
            comments_only: true,
        }
        .visit_file_mut(&mut file);
        let rendered = prettyplease::unparse(&file);
        assert!(rendered.contains("Whether activity collection is enabled."));
        assert!(rendered.contains("Only the low bits that fit in the field are stored."));
        assert!(rendered.contains("# Safety"));
        assert!(rendered.contains("exclusively accessible during the call"));
        assert!(rendered.contains("remaining bits are zero"));
        assert!(rendered.contains("Use the generated accessors"));
    }

    #[test]
    fn test_header_comments_fill_gaps_without_replacing_scraped_contracts() {
        let mut primary: RawDocEntry = serde_json::from_str(
            r#"{
            "doc":"Full API contract.",
            "notes":[{"type":"note","doc":"Note that errors may come from earlier launches."},{"type":"warning","doc":"Not thread safe."}],
            "see_also":[{"name":"cuOther","uri":"https://example.com/other"},{"name":"::cuPlain()"},{"name":"cuDocumented (C API)"},{"name":"cuDocumented (C++ API)","uri":"https://example.com/cpp"},{"name":"cuOther","uri":"https://example.com/other"}],
            "deprecated":true,
            "members":{"flags":{"doc":"Only documented flags are accepted.","notes":[{"type":"deprecated","doc":"Use `mode` instead."}]}}
        }"#,
        )
        .unwrap();
        let header = serde_json::from_str(
            r#"{
            "doc":"Short header description.",
            "notes":[{"type":"note","doc":"Header note."}],
            "members":{
                "flags":{"doc":"Flags."},
                "bytes":{"doc":"Number of bytes to process."}
            }
        }"#,
        )
        .unwrap();
        primary.fill_missing(header);
        let entry = DocEntry::from_raw("cuDocumented", primary);
        assert_eq!(
            entry.item_doc.as_deref(),
            Some(
                "Full API contract.\n\nNote that errors may come from earlier launches.\n\nWarning: Not thread safe.\n\nSee also: [`cuOther`](https://example.com/other), `cuPlain`, [cuDocumented (C++ API)](https://example.com/cpp)."
            )
        );
        assert_eq!(entry.deprecated, Some(true));
        assert_eq!(
            entry.find_member_doc("flags"),
            Some("Only documented flags are accepted.\n\nDeprecated: Use `mode` instead.")
        );
        assert_eq!(
            entry.find_member_doc("bytes"),
            Some("Number of bytes to process.")
        );

        // The runtime renames driver types, and a header's enumerator values name the driver's constants.
        let mut runtime = collect_symbols_from_items(
            &parse_file(
                "pub use crate::driver::{cudaError_enum as cudaError_t, CUpos as cudaPos};",
            )
            .unwrap()
            .items,
        );
        let driver = collect_symbols_from_items(
            &parse_file(
                "pub struct cudaError_enum(pub u32); impl cudaError_enum { pub const CUDA_ERROR_OUT_OF_MEMORY: cudaError_enum = cudaError_enum(2); } pub type CUpos = CUpos_st; pub struct CUpos_st { pub type_: u32 } pub fn cuMemcpy() {}",
            )
            .unwrap()
            .items,
        );
        runtime.outer.push(("crate::driver".to_string(), driver));
        runtime.link_enumerators(&BTreeMap::from([(
            "cudaErrorMemoryAllocation".to_string(),
            ("cudaError".to_string(), 2),
        )]));
        assert_eq!(
            normalize_doc_text(
                "Returns [cudaErrorMemoryAllocation](https://example.com/e) for [0, 8) bytes, sets [cudaPos::type](https://example.com/f), and speeds up [cuMemcpy](https://example.com/m)\\*(), unlike [cudaPos (C++ API)](https://example.com/cpp).",
                &runtime
            ),
            "Returns [`cudaError_t::CUDA_ERROR_OUT_OF_MEMORY`] for [0, 8) bytes, sets [`cudaPos::type`](crate::driver::CUpos_st::type_), and speeds up [`cuMemcpy*()`](crate::driver::cuMemcpy), unlike [cudaPos (C++ API)](https://example.com/cpp)."
        );
    }

    #[test]
    fn test_opaque_tag_docs_require_a_declared_pointer_alias() {
        let mut file = parse_file("pub struct NativeTag { _unused: [u8; 0] } pub type NativeHandle = *mut NativeTag; pub struct Other { pub value: u32 }").unwrap();
        let mut docs = DocDatabase::from_entries(BTreeMap::new());
        let symbols = collect_symbols_from_items(&file.items);
        docs.document_opaque_tags(&file, &symbols);
        BindingDocumenter {
            docs: &docs,
            symbols: &symbols,
            comments_only: true,
        }
        .visit_file_mut(&mut file);
        let rendered = prettyplease::unparse(&file);
        assert!(rendered.contains("Incomplete native type used by [`NativeHandle`] handles."));
        assert!(docs.find_item_doc("Other", &symbols).is_none());
    }

    #[test]
    fn test_versioned_and_per_thread_symbols_find_the_base_api_comment() {
        let mut entries: BTreeMap<String, RawDocEntry> = serde_json::from_str(
            r#"{
            "cuCtxCreate":{"doc":"Creates a CUDA context."},
            "cuCtxCreate_v4":{"doc":"Header comment of the versioned declaration."},
            "cuEventCreate":{"overloads":[
                {"language":"c++","doc":"Template overload."},
                {"language":"c","doc":"Creates an event."}
            ]}
        }"#,
        )
        .unwrap();
        entries.get_mut("cuCtxCreate_v4").unwrap().supplemental = true;
        let entries = entries
            .into_iter()
            .map(|(name, entry)| (name, entry.select_overload()))
            .collect();
        let docs = DocDatabase::from_entries(entries);
        let symbols = SymbolIndex::default();
        assert_eq!(
            docs.find_item_doc("cuCtxCreate_v4", &symbols).as_deref(),
            Some("Creates a CUDA context.")
        );
        assert_eq!(
            docs.find_item_doc("cuEventCreate", &symbols).as_deref(),
            Some("Creates an event.")
        );
        assert!(
            binding_name_candidates("cuStreamBeginCapture_v2_ptsz")
                .contains(&"cuStreamBeginCapture".to_owned())
        );
        assert!(
            binding_name_candidates("__nvJitLinkCreate_13_4")
                .contains(&"nvJitLinkCreate".to_owned())
        );
    }

    #[test]
    fn test_enum_member_comments_prefer_the_owner_and_fall_back_to_native_tables() {
        let entries = serde_json::from_str(
            r#"{
            "Mode":{"members":{"FAST":"Fast mode for this enum."}},
            "FAST":{"doc":"Native table description."}
        }"#,
        )
        .unwrap();
        let docs = DocDatabase::from_entries(entries);
        let symbols = SymbolIndex::default();
        assert_eq!(
            docs.find_member_doc("Mode", "FAST", &symbols),
            Some("Fast mode for this enum.")
        );
        assert_eq!(
            docs.find_member_doc("OtherMode", "FAST", &symbols),
            Some("Native table description.")
        );
        assert_eq!(docs.find_member_doc("Mode", "UNKNOWN", &symbols), None);
    }

    #[test]
    fn test_injecting_a_table_comment_is_idempotent() {
        let entries =
            serde_json::from_str(r#"{"NATIVE_FAST":{"doc":"Uses the fast compute mode."}}"#)
                .unwrap();
        let docs = DocDatabase::from_entries(entries);
        let mut file = parse_file("pub enum Mode { NATIVE_FAST = 1 }").unwrap();
        let symbols = collect_symbols_from_items(&file.items);
        let mut documenter = BindingDocumenter {
            docs: &docs,
            symbols: &symbols,
            comments_only: true,
        };
        documenter.visit_file_mut(&mut file);
        let first = prettyplease::unparse(&file);
        documenter.visit_file_mut(&mut file);
        assert_eq!(prettyplease::unparse(&file), first);
        assert!(first.contains("/// Uses the fast compute mode."));
    }

    #[test]
    fn test_comments_only_preserves_existing_deprecation_attributes() {
        let entries = serde_json::from_str(
            r#"{
            "OldMode":{"doc":"Old mode values.","deprecated":false},
            "NewMode":{"doc":"New mode values.","deprecated":true}
        }"#,
        )
        .unwrap();
        let docs = DocDatabase::from_entries(entries);
        let mut file =
            parse_file("#[deprecated] pub enum OldMode { A } pub enum NewMode { B }").unwrap();
        let symbols = collect_symbols_from_items(&file.items);
        BindingDocumenter {
            docs: &docs,
            symbols: &symbols,
            comments_only: true,
        }
        .visit_file_mut(&mut file);
        let syn::Item::Enum(old) = &file.items[0] else {
            panic!("expected enum")
        };
        let syn::Item::Enum(new) = &file.items[1] else {
            panic!("expected enum")
        };
        assert!(
            old.attrs
                .iter()
                .any(|attr| attr.path().is_ident("deprecated"))
        );
        assert!(
            !new.attrs
                .iter()
                .any(|attr| attr.path().is_ident("deprecated"))
        );
    }
}
