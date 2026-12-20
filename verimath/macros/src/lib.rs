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

struct AttrArgs {
    outputs: Vec<Output>,
    buffers: Option<Vec<Ident>>,
}

impl Parse for AttrArgs {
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
        let outputs: Vec<Output> = list.into_iter().collect();

        let buffers = if s.peek(Token![,]) {
            s.parse::<Token![,]>()?;
            if s.is_empty() {
                None
            } else {
                let clause: Ident = s.parse()?;
                if clause != "buffers" {
                    return Err(Error::new(
                        clause.span(),
                        "expected optional buffers(name, ...)",
                    ));
                }
                let buf_args;
                parenthesized!(buf_args in s);
                let buf_list = buf_args.parse_terminated(Ident::parse, Token![,])?;
                if buf_list.is_empty() {
                    return Err(buf_args.error("buffers(...) cannot be empty"));
                }
                Some(buf_list.into_iter().collect())
            }
        } else {
            None
        };
        if !s.is_empty() {
            return Err(s.error("unexpected trailing tokens in #[function(...)]"));
        }
        Ok(Self { outputs, buffers })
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

// Insert the same invariant lifetime in every argument and return value. Preserve
// the original paths and the element and rank tokens for all typed projections.
fn shape(ty: &mut Type) -> Result<Tokens> {
    if let Type::Path(path) = ty
        && let Some(last) = path.path.segments.last_mut()
        && last.ident == "Value"
        && let PathArguments::AngleBracketed(params) = &mut last.arguments
        && params.args.len() == 2
    {
        let arguments = &params.args;
        let shape = quote!(#arguments);
        params.args.insert(0, parse_quote!('__math));
        return Ok(shape);
    }
    Err(Error::new_spanned(ty, "expected Value<Element, RANK>"))
}

/// Project a module-level function. Name return positions with `outputs(y, ...)`;
/// `next = old` shares the old input's storage. Optional `buffers(c, b, a)` assigns
/// explicit buffer slot ordinals (`0, 1, ...`) independent of argument order.
/// The function remains callable as an ordinary Rust helper.
#[proc_macro_attribute]
pub fn function(args: TokenStream, item: TokenStream) -> TokenStream {
    let attr = parse_macro_input!(args as AttrArgs);
    let function = parse_macro_input!(item as Function);
    expand(attr, function)
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

fn expand(attr: AttrArgs, Function(attrs, vis, mut sig, body): Function) -> Result<Tokens> {
    let outputs = attr.outputs;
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

    // Validate explicit buffer ordering when `buffers(...)` is provided.
    let mut reserve_stmt = quote!();
    let mut input_slots: Vec<Tokens> = vec![quote!(::core::option::Option::None); names.len()];
    let mut output_slots: Vec<Tokens> = vec![quote!(::core::option::Option::None); outputs.len()];
    if let Some(buf_order) = &attr.buffers {
        for (slot_idx, ident) in buf_order.iter().enumerate() {
            if buf_order[..slot_idx].iter().any(|prev| prev == ident) {
                return Err(Error::new(
                    ident.span(),
                    "duplicate name in buffers(...) ordering",
                ));
            }
            let slot_u32 = u32::try_from(slot_idx)
                .map_err(|_| Error::new(ident.span(), "too many buffers"))?;
            if let Some(pos) = names.iter().position(|n| n == ident) {
                input_slots[pos] = quote!(::core::option::Option::Some(#slot_u32));
            } else if let Some(pos) = outputs.iter().position(|o| o.name == *ident) {
                if outputs[pos].old.is_some() {
                    return Err(Error::new(
                        ident.span(),
                        "in-place update output shares its input buffer slot; list the input name instead",
                    ));
                }
                output_slots[pos] = quote!(::core::option::Option::Some(#slot_u32));
            } else {
                return Err(Error::new(
                    ident.span(),
                    "unknown parameter or output name in buffers(...)",
                ));
            }
        }
        for Output { name, old } in &outputs {
            if old.is_none() && !buf_order.iter().any(|b| b == name) {
                return Err(Error::new(
                    name.span(),
                    "every non-update output must appear in buffers(...)",
                ));
            }
        }
        let count = buf_order.len();
        reserve_stmt = quote!(__module.reserve_buffers(#count)?;);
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
    // Resolve each element and const rank in the signature's original module.
    // The generated module never imports any of the author's other names.
    let function = &sig.ident;
    let mut projections = Vec::new();
    let mut slots = Vec::new();
    for (i, shape) in types.iter().chain(&results).enumerate() {
        let role = if i < types.len() {
            quote!(::verimath::Input)
        } else {
            quote!(::verimath::Output)
        };
        projections.push(quote! {
            impl ::verimath::definition::Slot<#i> for #function::Definition {
                type Tensor = ::verimath::Tensor<#shape>;
                type Port<'id> = ::verimath::Port<'id, #role, #shape>;
                type Reference<'id> = ::verimath::Reference<'id, #shape>;
            }
        });
        slots.push(quote!(<Definition as ::verimath::definition::Slot<#i>>));
    }
    let (inputs, results) = slots.split_at(types.len());
    let arg_index = 0..inputs.len();
    let ret_index = inputs.len()..slots.len();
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
            quote!(__module.update(#prev, #val)?;)
        } else {
            let shape = &results[i];
            let out_slot = &output_slots[i];
            layouts.push(quote!(pub #name: #shape::Tensor));
            quote!(__module.output_at(#out_slot, __tensors.#name, #val)?;)
        });
    }
    let out: Vec<_> = outputs.iter().map(|o| &o.name).collect();
    Ok(quote! {
        #(#attrs)* #vis #sig #body
        #(#projections)*
        #vis mod #function {
            pub struct Tensors {
                #(pub #names: #inputs::Tensor,)*
                #(#layouts,)*
            }
            pub struct Definition;
            #[derive(Clone, Copy)]
            pub struct Ports<'id> {
                #(pub #names: #inputs::Port<'id>,)*
                #(pub #out: #results::Port<'id>,)*
            }
            pub struct Math<'id> {
                #(pub #names: #inputs::Reference<'id>,)*
                #(pub #out: #results::Reference<'id>,)*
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
                fn project<'id>(scope: ::verimath::definition::Scope<'id>) -> ::verimath::Result<Op<'id>> {
                    ::core::result::Result::Ok(Op(Ports {
                        #(#names: scope.input(#arg_index)?,)*
                        #(#out: scope.output(#ret_index)?,)*
                    }))
                }
            }
            pub fn freeze(__tensors: Tensors, contract: ::verimath::Contract) -> ::verimath::Result<::verimath::Frozen<Definition>> {
                ::verimath::definition::define(contract, |__module| {
                    #reserve_stmt
                    #(let #args = __module.input_at(#input_slots, __tensors.#names)?;)*
                    let #pattern = super::#function(#(#args),*);
                    #(#writes)*
                    ::core::result::Result::Ok(())
                })
            }
        }
    })
}
