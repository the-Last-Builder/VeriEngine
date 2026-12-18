//! Project a typed interface. Rust compiles the function body; no expression parser runs here.
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use proc_macro::TokenStream;
use proc_macro2::TokenStream as Tokens;
use quote::{format_ident, quote};
use syn::{
    Attribute, Error, FnArg, Ident, Pat, PathArguments, Result, ReturnType, Signature, Token, Type,
    Visibility, parenthesized,
    parse::{Parse, ParseStream},
    parse_macro_input, parse_quote,
    visit_mut::VisitMut,
};

struct Output {
    name: Ident,
    old: Option<Ident>,
}

impl Parse for Output {
    fn parse(s: ParseStream<'_>) -> Result<Self> {
        let name = s.parse()?;
        let old = if s.peek(Token![=]) {
            s.parse::<Token![=]>()?;
            Some(s.parse()?)
        } else {
            None
        };
        Ok(Self { name, old })
    }
}

struct Outputs(Vec<Output>);
impl Parse for Outputs {
    fn parse(s: ParseStream<'_>) -> Result<Self> {
        let head: Ident = s.parse()?;
        if head != "outputs" {
            return Err(Error::new(head.span(), "expected outputs(name, ...)"));
        }
        let args;
        parenthesized!(args in s);
        let list = args.parse_terminated(Output::parse, Token![,])?;
        if list.is_empty() {
            return Err(args.error("at least one output is required"));
        }
        Ok(Self(list.into_iter().collect()))
    }
}

struct Function(Vec<Attribute>, Visibility, Signature, Tokens);
impl Parse for Function {
    fn parse(s: ParseStream<'_>) -> Result<Self> {
        Ok(Self(
            s.call(Attribute::parse_outer)?,
            s.parse()?,
            s.parse()?,
            s.parse()?,
        ))
    }
}

// The interface lives one module below the original signature. Only paths
// relative to its lexical module change; never visit the Rust body.
struct InChild;

impl VisitMut for InChild {
    fn visit_path_mut(&mut self, path: &mut syn::Path) {
        if let Some(first) = path.segments.first_mut() {
            if first.ident == "self" {
                first.ident = Ident::new("super", first.ident.span());
            } else if first.ident == "super" {
                let parent = syn::PathSegment::from(first.ident.clone());
                path.segments.insert(0, parent);
            }
        }
        syn::visit_mut::visit_path_mut(self, path);
    }
}

// Insert the same invariant lifetime in every argument and return value. Preserve
// the original paths and the element and rank tokens for all typed projections.
fn shape(ty: &mut Type) -> Result<Tokens> {
    if let Type::Path(path) = ty
        && let Some(last) = path.path.segments.last_mut()
        && last.ident == "Value"
        && let PathArguments::AngleBracketed(params) = &mut last.arguments
        && params.args.len() == 2
    {
        let mut arguments = params.args.clone();
        for arg in &mut arguments {
            InChild.visit_generic_argument_mut(arg);
        }
        let shape = quote!(#arguments);
        params.args.insert(0, parse_quote!('__math));
        return Ok(shape);
    }
    Err(Error::new_spanned(ty, "expected Value<Element, RANK>"))
}

/// Project a module-level function. Name return positions with `outputs(y, ...)`;
/// `next = old` shares the old input's storage. The function remains callable
/// as an ordinary Rust helper.
#[proc_macro_attribute]
pub fn function(args: TokenStream, item: TokenStream) -> TokenStream {
    let Outputs(outputs) = parse_macro_input!(args as Outputs);
    let function = parse_macro_input!(item as Function);
    expand(outputs, function)
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

fn expand(outputs: Vec<Output>, Function(attrs, vis, mut sig, body): Function) -> Result<Tokens> {
    if !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
        || sig.unsafety.is_some()
        || sig.constness.is_some()
        || sig.asyncness.is_some()
        || sig.abi.is_some()
        || sig.variadic.is_some()
    {
        return Err(Error::new_spanned(sig, "expected a concrete Rust function"));
    }
    sig.generics.params.push(parse_quote!('__math));
    let mut names = Vec::new();
    let mut types = Vec::new();
    for arg in &mut sig.inputs {
        let FnArg::Typed(param) = arg else {
            return Err(Error::new_spanned(arg, "expected a free function"));
        };
        let Pat::Ident(id) = &*param.pat else {
            return Err(Error::new_spanned(&param.pat, "expected a named input"));
        };
        if id.by_ref.is_some() || id.subpat.is_some() {
            return Err(Error::new_spanned(id, "expected an input name"));
        }
        names.push(id.ident.clone());
        types.push(shape(&mut param.ty)?);
    }
    let ReturnType::Type(_, result) = &mut sig.output else {
        return Err(Error::new_spanned(sig, "expected return values"));
    };
    let tuple = matches!(&**result, Type::Tuple(_));
    let results = match &mut **result {
        Type::Tuple(t) => t.elems.iter_mut().map(shape).collect::<Result<Vec<_>>>()?,
        t => vec![shape(t)?],
    };
    if results.len() != outputs.len() {
        return Err(Error::new_spanned(
            result,
            "outputs must name each return value exactly once",
        ));
    }
    let args: Vec<_> = (0..names.len())
        .map(|i| format_ident!("__arg{i}"))
        .collect();
    let ret: Vec<_> = (0..results.len())
        .map(|i| format_ident!("__ret{i}"))
        .collect();
    let pattern = if tuple {
        quote!((#(#ret,)*))
    } else {
        quote!(#(#ret)*)
    };
    let mut layouts = Vec::new();
    let mut writes = Vec::new();
    for (i, Output { name, old }) in outputs.iter().enumerate() {
        if names.contains(name) || outputs[..i].iter().any(|o| o.name == *name) {
            return Err(Error::new(name.span(), "interface names must be distinct"));
        }
        let val = &ret[i];
        writes.push(if let Some(old) = old {
            let Some(pos) = names.iter().position(|n| n == old) else {
                return Err(Error::new(
                    old.span(),
                    "expected the name of an input to update",
                ));
            };
            if outputs[..i].iter().any(|o| o.old.as_ref() == Some(old)) {
                return Err(Error::new(old.span(), "an input has at most one update"));
            }
            let prev = &args[pos];
            quote!(#name: __module.update(#prev.0, #val)?)
        } else {
            let shape = &results[i];
            layouts.push(quote!(pub #name: ::verimath::Tensor<#shape>));
            quote!(#name: __module.output(__tensors.#name, #val)?)
        });
    }
    let function = &sig.ident;
    let out: Vec<_> = outputs.iter().map(|o| &o.name).collect();
    Ok(quote! {
        #(#attrs)* #vis #sig #body
        #vis mod #function {
            use super::*;
            pub struct Tensors {
                #(pub #names: ::verimath::Tensor<#types>,)*
                #(#layouts,)*
            }
            pub struct Definition {
                #(#names: ::verimath::definition::Field<::verimath::Input, #types>,)*
                #(#out: ::verimath::definition::Field<::verimath::Output, #results>,)*
            }
            #[derive(Clone, Copy)]
            pub struct Ports<'id> {
                #(pub #names: ::verimath::Port<'id, ::verimath::Input, #types>,)*
                #(pub #out: ::verimath::Port<'id, ::verimath::Output, #results>,)*
            }
            pub struct Math<'id> {
                #(pub #names: ::verimath::Reference<'id, #types>,)*
                #(pub #out: ::verimath::Reference<'id, #results>,)*
            }
            pub struct Op<'id>(Ports<'id>);
            impl<'id> Op<'id> {
                pub fn ports(&self) -> &Ports<'id> { &self.0 }
                pub fn math(&self) -> Math<'id> {
                    Math { #(#names: self.0.#names.math(),)* #(#out: self.0.#out.math(),)* }
                }
            }
            impl ::verimath::definition::Function for Definition {
                type Op<'id> = Op<'id>;
                fn project<'id>(&self, scope: ::verimath::definition::Scope<'id>) -> Op<'id> {
                    Op(Ports { #(#names: self.#names.bind(scope),)* #(#out: self.#out.bind(scope),)* })
                }
            }
            pub fn freeze(__tensors: Tensors, contract: ::verimath::Contract) -> ::verimath::Result<::verimath::Frozen<Definition>> {
                ::verimath::definition::define(contract, |__module| {
                    #(let #args = __module.input(__tensors.#names)?;)*
                    let #pattern = super::#function(#(#args.0),*);
                    Ok(Definition { #(#names: #args.1,)* #(#writes,)* })
                })
            }
        }
    })
}
