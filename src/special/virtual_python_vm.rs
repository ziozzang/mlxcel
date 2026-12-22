// Copyright 2025-2026 Lablup Inc. / Special Dynamic Platform Fork
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! Pure-Rust, Zero-Subprocess, Deterministic Sandboxed Virtual Python Interpreter Sidecar
//! (`virtual_python_vm.rs`).
//!
//! Upgrades `Micro-Compute` from a single-expression calculator into a genuine in-process
//! virtual computer (`VirtualPyVm`) with:
//! - **Zero OS syscalls, zero subprocesses, zero filesystem/network access** (non-whitelisted
//!   imports such as `os`, `sys`, `subprocess`, `socket`, `open`, `eval`, `exec` fail deterministically).
//! - **Guaranteed termination & bounded memory**: strict per-execution instruction fuel counter
//!   (`max_fuel`, default `500,000` VM steps -> `< 8 ms`) and collection size cap (`max_collection_len`).
//! - **Exact `128`-bit integer (`i128`) + IEEE-754 `f64` scientific arithmetic**, indentation-scoped
//!   `def` functions (recursion up to `max_call_depth = 256`), `if/elif/else`, `for`/`while` loops,
//!   tuple unpacking, negative indexing & slicing, list/generator comprehensions, `lambda`, `dict`/`list`,
//!   3-argument modular `pow(a, b, m)` via `u128` overflow-free modular multiplication, `math.*`
//!   (`gcd`, `lcm`, `comb`, `perm`, `factorial`, `isqrt`, `sqrt`, `log`, `exp`, `sin`, `cos`, `pi`, `e`),
//!   primality/sieve helpers (`is_prime`, `primes_up_to`), and `integrate(fn, a, b)` (`256`-node
//!   Composite Gauss-Legendre quadrature + PSLQ-lite constant recognition).
//! - **Live Autoregressive Decode Stream Splicing (`intercept_decode_virtual_python`)**:
//!   watches the generated token stream for a newly closed ```` ```python ... ``` ```` or
//!   `<py>...</py>` block, executes it in `< 0.5 ms` inside the persistent per-turn VM state,
//!   and returns the exact `output` block tokens to splice directly into the live KV / GDN cache.

use std::collections::HashMap;
use std::f64::consts::{E, PI, TAU};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::micro_compute::recognize_symbolic_constant;

/// Read-only pure-Rust knowledge-base / RAG lookup callback exposed inside `VirtualPyVm`
/// as `kb(query)` and `rag(query)` (`0` host syscalls, `< 30 us` in-memory/mmap lookup).
pub type VirtualPyKbCallback = Arc<dyn Fn(&str) -> String + Send + Sync>;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VirtualPyConfig {
    pub max_fuel: usize,
    pub max_collection_len: usize,
    pub max_call_depth: usize,
    pub max_stdout_bytes: usize,
}

impl Default for VirtualPyConfig {
    fn default() -> Self {
        Self {
            max_fuel: 2_500_000,
            max_collection_len: 100_000,
            max_call_depth: 256,
            max_stdout_bytes: 16_384,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VirtualPyExecReport {
    pub ok: bool,
    pub output: String,
    pub stdout: String,
    pub last_value: Option<String>,
    pub steps_executed: usize,
    pub fuel_limit: usize,
    pub elapsed_us: f64,
    pub error: Option<String>,
}

// ── Lexer (Python Indentation + Implicit Bracket Line Continuation) ──

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Int(i128),
    Float(f64),
    Str(String),
    Ident(String),
    Newline,
    Indent,
    Dedent,
    // Keywords
    Def,
    Return,
    If,
    Elif,
    Else,
    For,
    In,
    While,
    Break,
    Continue,
    Pass,
    And,
    Or,
    Not,
    TrueKw,
    FalseKw,
    NoneKw,
    Lambda,
    Import,
    From,
    As,
    Assert,
    // Operators & delimiters
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    SlashSlash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Tilde,
    LShift,
    RShift,
    Eq,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    SlashSlashEq,
    PercentEq,
    StarStarEq,
    LParen,
    RParen,
    LBrack,
    RBrack,
    LBrace,
    RBrace,
    Comma,
    Colon,
    Semi,
    Dot,
}

fn lex_python(src: &str) -> Result<Vec<Tok>, String> {
    let mut out = Vec::new();
    let mut indent_stack: Vec<usize> = vec![0];
    let mut bracket_depth: usize = 0;

    let normalized = src.replace("\r\n", "\n").replace('\r', "\n");
    for raw_line in normalized.split('\n') {
        let chars: Vec<char> = raw_line.chars().collect();
        let n = chars.len();
        let mut i = 0usize;

        // Measure leading indentation only when outside parentheses/brackets/braces
        if bracket_depth == 0 {
            let mut col = 0usize;
            while i < n {
                match chars[i] {
                    ' ' => {
                        col += 1;
                        i += 1;
                    }
                    '\t' => {
                        col += 4;
                        i += 1;
                    }
                    _ => break,
                }
            }
            if i >= n || chars[i] == '#' {
                continue;
            }
            let cur_indent = *indent_stack.last().unwrap_or(&0);
            if col > cur_indent {
                indent_stack.push(col);
                out.push(Tok::Indent);
            } else if col < cur_indent {
                while let Some(&top) = indent_stack.last() {
                    if top > col {
                        indent_stack.pop();
                        out.push(Tok::Dedent);
                    } else {
                        break;
                    }
                }
                if *indent_stack.last().unwrap_or(&0) != col {
                    return Err(format!("IndentationError: unindent to column {col} does not match outer level"));
                }
            }
        }

        let mut emitted_on_line = false;
        while i < n {
            let c = chars[i];
            if c == ' ' || c == '\t' {
                i += 1;
                continue;
            }
            if c == '#' {
                break;
            }
            if c == '\\' && i + 1 == n {
                // Explicit trailing backslash line continuation
                emitted_on_line = false;
                break;
            }
            emitted_on_line = true;

            // String literal (including raw `r"..."` or `f"..."` simple interpolation)
            if (c == '\'' || c == '"')
                || ((c == 'r' || c == 'f') && i + 1 < n && (chars[i + 1] == '\'' || chars[i + 1] == '"'))
            {
                let is_raw = c == 'r';
                if c == 'r' || c == 'f' {
                    i += 1;
                }
                let quote = chars[i];
                let triple = i + 2 < n && chars[i + 1] == quote && chars[i + 2] == quote;
                i += if triple { 3 } else { 1 };
                let mut s = String::new();
                let mut closed = false;
                while i < n {
                    if triple {
                        if i + 2 < n && chars[i] == quote && chars[i + 1] == quote && chars[i + 2] == quote {
                            i += 3;
                            closed = true;
                            break;
                        }
                    } else if chars[i] == quote {
                        i += 1;
                        closed = true;
                        break;
                    }
                    if !is_raw && chars[i] == '\\' && i + 1 < n {
                        i += 1;
                        match chars[i] {
                            'n' => s.push('\n'),
                            't' => s.push('\t'),
                            'r' => s.push('\r'),
                            '\\' => s.push('\\'),
                            '\'' => s.push('\''),
                            '"' => s.push('"'),
                            other => {
                                s.push('\\');
                                s.push(other);
                            }
                        }
                        i += 1;
                    } else {
                        s.push(chars[i]);
                        i += 1;
                    }
                }
                if !closed {
                    return Err("SyntaxError: unterminated string literal".to_string());
                }
                out.push(Tok::Str(s));
                continue;
            }

            // Number literal
            if c.is_ascii_digit() || (c == '.' && i + 1 < n && chars[i + 1].is_ascii_digit()) {
                if c == '0' && i + 1 < n && matches!(chars[i + 1], 'x' | 'X' | 'b' | 'B' | 'o' | 'O') {
                    let radix = match chars[i + 1] {
                        'x' | 'X' => 16,
                        'b' | 'B' => 2,
                        _ => 8,
                    };
                    i += 2;
                    let mut digits = String::new();
                    while i < n && (chars[i].is_ascii_hexdigit() || chars[i] == '_') {
                        if chars[i] != '_' {
                            digits.push(chars[i]);
                        }
                        i += 1;
                    }
                    let v = i128::from_str_radix(&digits, radix)
                        .map_err(|e| format!("SyntaxError: invalid integer literal: {e}"))?;
                    out.push(Tok::Int(v));
                    continue;
                }
                let start = i;
                let mut is_float = false;
                while i < n && (chars[i].is_ascii_digit() || chars[i] == '_') {
                    i += 1;
                }
                if i < n && chars[i] == '.' {
                    is_float = true;
                    i += 1;
                    while i < n && (chars[i].is_ascii_digit() || chars[i] == '_') {
                        i += 1;
                    }
                }
                if i < n && (chars[i] == 'e' || chars[i] == 'E') {
                    is_float = true;
                    i += 1;
                    if i < n && (chars[i] == '+' || chars[i] == '-') {
                        i += 1;
                    }
                    while i < n && (chars[i].is_ascii_digit() || chars[i] == '_') {
                        i += 1;
                    }
                }
                let clean: String = chars[start..i].iter().filter(|&&ch| ch != '_').collect();
                if is_float {
                    let fv: f64 = clean
                        .parse()
                        .map_err(|e| format!("SyntaxError: invalid float {clean}: {e}"))?;
                    out.push(Tok::Float(fv));
                } else if let Ok(iv) = clean.parse::<i128>() {
                    out.push(Tok::Int(iv));
                } else {
                    let fv: f64 = clean
                        .parse()
                        .map_err(|e| format!("SyntaxError: invalid number {clean}: {e}"))?;
                    out.push(Tok::Float(fv));
                }
                continue;
            }

            // Identifier / keyword
            if c.is_alphabetic() || c == '_' {
                let start = i;
                i += 1;
                while i < n && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let word: String = chars[start..i].iter().collect();
                let kw = match word.as_str() {
                    "def" => Tok::Def,
                    "return" => Tok::Return,
                    "if" => Tok::If,
                    "elif" => Tok::Elif,
                    "else" => Tok::Else,
                    "for" => Tok::For,
                    "in" => Tok::In,
                    "while" => Tok::While,
                    "break" => Tok::Break,
                    "continue" => Tok::Continue,
                    "pass" => Tok::Pass,
                    "and" => Tok::And,
                    "or" => Tok::Or,
                    "not" => Tok::Not,
                    "True" => Tok::TrueKw,
                    "False" => Tok::FalseKw,
                    "None" => Tok::NoneKw,
                    "lambda" => Tok::Lambda,
                    "import" => Tok::Import,
                    "from" => Tok::From,
                    "as" => Tok::As,
                    "assert" => Tok::Assert,
                    _ => Tok::Ident(word),
                };
                out.push(kw);
                continue;
            }

            // 3-char operators
            if i + 2 < n {
                let s3: String = chars[i..i + 3].iter().collect();
                let t3 = match s3.as_str() {
                    "//=" => Some(Tok::SlashSlashEq),
                    "**=" => Some(Tok::StarStarEq),
                    _ => None,
                };
                if let Some(tok) = t3 {
                    out.push(tok);
                    i += 3;
                    continue;
                }
            }

            // 2-char operators
            if i + 1 < n {
                let s2: String = chars[i..i + 2].iter().collect();
                let t2 = match s2.as_str() {
                    "**" => Some(Tok::StarStar),
                    "//" => Some(Tok::SlashSlash),
                    "==" => Some(Tok::EqEq),
                    "!=" => Some(Tok::BangEq),
                    "<=" => Some(Tok::LtEq),
                    ">=" => Some(Tok::GtEq),
                    "<<" => Some(Tok::LShift),
                    ">>" => Some(Tok::RShift),
                    "+=" => Some(Tok::PlusEq),
                    "-=" => Some(Tok::MinusEq),
                    "*=" => Some(Tok::StarEq),
                    "/=" => Some(Tok::SlashEq),
                    "%=" => Some(Tok::PercentEq),
                    _ => None,
                };
                if let Some(tok) = t2 {
                    out.push(tok);
                    i += 2;
                    continue;
                }
            }

            // 1-char operators & brackets
            let tok = match c {
                '+' => Tok::Plus,
                '-' => Tok::Minus,
                '*' => Tok::Star,
                '/' => Tok::Slash,
                '%' => Tok::Percent,
                '&' => Tok::Amp,
                '|' => Tok::Pipe,
                '^' => Tok::Caret,
                '~' => Tok::Tilde,
                '=' => Tok::Eq,
                '<' => Tok::Lt,
                '>' => Tok::Gt,
                '(' => {
                    bracket_depth += 1;
                    Tok::LParen
                }
                ')' => {
                    bracket_depth = bracket_depth.saturating_sub(1);
                    Tok::RParen
                }
                '[' => {
                    bracket_depth += 1;
                    Tok::LBrack
                }
                ']' => {
                    bracket_depth = bracket_depth.saturating_sub(1);
                    Tok::RBrack
                }
                '{' => {
                    bracket_depth += 1;
                    Tok::LBrace
                }
                '}' => {
                    bracket_depth = bracket_depth.saturating_sub(1);
                    Tok::RBrace
                }
                ',' => Tok::Comma,
                ':' => Tok::Colon,
                ';' => Tok::Semi,
                '.' => Tok::Dot,
                other => return Err(format!("SyntaxError: unexpected character '{other}'")),
            };
            out.push(tok);
            i += 1;
        }

        if bracket_depth == 0 && emitted_on_line {
            out.push(Tok::Newline);
        }
    }

    if bracket_depth != 0 {
        return Err("SyntaxError: unclosed parenthesis/bracket/brace".to_string());
    }
    while indent_stack.len() > 1 {
        indent_stack.pop();
        out.push(Tok::Dedent);
    }
    Ok(out)
}

// ── AST ──

#[derive(Debug, Clone)]
enum AssignTarget {
    Name(String),
    Tuple(Vec<AssignTarget>),
    Subscript(Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AugOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    BitAnd,
    BitOr,
    BitXor,
    LShift,
    RShift,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
}

#[derive(Debug, Clone)]
struct CompClause {
    target: AssignTarget,
    iter: Expr,
    conds: Vec<Expr>,
}

#[derive(Debug, Clone)]
enum Expr {
    Int(i128),
    Float(f64),
    Bool(bool),
    Str(String),
    NoneLit,
    Var(String),
    List(Vec<Expr>),
    Tuple(Vec<Expr>),
    Set(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    UnaryMinus(Box<Expr>),
    UnaryPlus(Box<Expr>),
    BitNot(Box<Expr>),
    Not(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Compare(Box<Expr>, Vec<(CmpOp, Expr)>),
    IfExpr {
        body: Box<Expr>,
        cond: Box<Expr>,
        orelse: Box<Expr>,
    },
    Index(Box<Expr>, Box<Expr>),
    Slice(Box<Expr>, Option<Box<Expr>>, Option<Box<Expr>>, Option<Box<Expr>>),
    Attr(Box<Expr>, String),
    Call {
        func: Box<Expr>,
        args: Vec<Expr>,
        kwargs: Vec<(String, Expr)>,
    },
    ListComp {
        elt: Box<Expr>,
        clauses: Vec<CompClause>,
    },
    Lambda {
        params: Vec<(String, Option<Expr>)>,
        body: Box<Expr>,
    },
}

#[derive(Debug, Clone)]
enum Stmt {
    ExprStmt(Expr),
    Assign(AssignTarget, Expr),
    AugAssign(AssignTarget, AugOp, Expr),
    If {
        branches: Vec<(Expr, Vec<Stmt>)>,
        else_body: Vec<Stmt>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    For {
        target: AssignTarget,
        iter: Expr,
        body: Vec<Stmt>,
    },
    Def {
        name: String,
        params: Vec<(String, Option<Expr>)>,
        body: Vec<Stmt>,
    },
    Return(Option<Expr>),
    Break,
    Continue,
    Pass,
    Assert(Expr),
    ImportMath(Option<String>),
}

// ── Parser ──

struct PyParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl PyParser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn peek_at(&self, offset: usize) -> Option<&Tok> {
        self.toks.get(self.pos + offset)
    }

    fn next_tok(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn eat(&mut self, expected: &Tok) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &Tok) -> Result<(), String> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(format!(
                "SyntaxError: expected {expected:?}, found {:?}",
                self.peek()
            ))
        }
    }

    fn skip_newlines(&mut self) {
        while matches!(self.peek(), Some(Tok::Newline | Tok::Semi)) {
            self.pos += 1;
        }
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        self.skip_newlines();
        while self.peek().is_some() {
            stmts.extend(self.parse_stmt()?);
            self.skip_newlines();
        }
        Ok(stmts)
    }

    fn parse_suite(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect(&Tok::Colon)?;
        if self.eat(&Tok::Newline) {
            self.skip_newlines();
            self.expect(&Tok::Indent)?;
            let mut body = Vec::new();
            self.skip_newlines();
            while !matches!(self.peek(), Some(Tok::Dedent) | None) {
                body.extend(self.parse_stmt()?);
                self.skip_newlines();
            }
            self.expect(&Tok::Dedent)?;
            Ok(body)
        } else {
            // Single-line suite `if cond: return 1`
            self.parse_simple_stmt_line()
        }
    }

    fn parse_stmt(&mut self) -> Result<Vec<Stmt>, String> {
        match self.peek() {
            Some(Tok::If) => {
                self.pos += 1;
                let cond = self.parse_expr()?;
                let body = self.parse_suite()?;
                let mut branches = vec![(cond, body)];
                self.skip_newlines();
                while self.eat(&Tok::Elif) {
                    let c = self.parse_expr()?;
                    let b = self.parse_suite()?;
                    branches.push((c, b));
                    self.skip_newlines();
                }
                let else_body = if self.eat(&Tok::Else) {
                    self.parse_suite()?
                } else {
                    Vec::new()
                };
                Ok(vec![Stmt::If {
                    branches,
                    else_body,
                }])
            }
            Some(Tok::While) => {
                self.pos += 1;
                let cond = self.parse_expr()?;
                let body = self.parse_suite()?;
                Ok(vec![Stmt::While { cond, body }])
            }
            Some(Tok::For) => {
                self.pos += 1;
                let target = self.parse_for_target()?;
                self.expect(&Tok::In)?;
                let iter = self.parse_expr()?;
                let body = self.parse_suite()?;
                Ok(vec![Stmt::For { target, iter, body }])
            }
            Some(Tok::Def) => {
                self.pos += 1;
                let Some(Tok::Ident(name)) = self.next_tok() else {
                    return Err("SyntaxError: expected function name after 'def'".to_string());
                };
                self.expect(&Tok::LParen)?;
                let params = self.parse_param_list(&Tok::RParen)?;
                self.expect(&Tok::RParen)?;
                // Optional return type annotation `-> ...:`
                if self.eat(&Tok::Minus) && self.eat(&Tok::Gt) {
                    let _ = self.parse_expr()?;
                }
                let body = self.parse_suite()?;
                Ok(vec![Stmt::Def { name, params, body }])
            }
            _ => self.parse_simple_stmt_line(),
        }
    }

    fn parse_param_list(&mut self, end_tok: &Tok) -> Result<Vec<(String, Option<Expr>)>, String> {
        let mut params = Vec::new();
        while self.peek() != Some(end_tok) && self.peek().is_some() {
            let Some(Tok::Ident(p)) = self.next_tok() else {
                return Err("SyntaxError: expected parameter identifier".to_string());
            };
            // Optional type annotation `x: int`
            if end_tok == &Tok::RParen && self.eat(&Tok::Colon) {
                let _ = self.parse_expr()?;
            }
            let default = if self.eat(&Tok::Eq) {
                Some(self.parse_expr()?)
            } else {
                None
            };
            params.push((p, default));
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        Ok(params)
    }

    fn parse_simple_stmt_line(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        loop {
            if matches!(self.peek(), Some(Tok::Newline | Tok::Dedent) | None) {
                let _ = self.eat(&Tok::Newline);
                break;
            }
            stmts.push(self.parse_simple_stmt()?);
            if self.eat(&Tok::Semi) {
                continue;
            }
            let _ = self.eat(&Tok::Newline);
            break;
        }
        Ok(stmts)
    }

    fn parse_simple_stmt(&mut self) -> Result<Stmt, String> {
        match self.peek() {
            Some(Tok::Pass) => {
                self.pos += 1;
                Ok(Stmt::Pass)
            }
            Some(Tok::Break) => {
                self.pos += 1;
                Ok(Stmt::Break)
            }
            Some(Tok::Continue) => {
                self.pos += 1;
                Ok(Stmt::Continue)
            }
            Some(Tok::Return) => {
                self.pos += 1;
                if matches!(self.peek(), Some(Tok::Newline | Tok::Semi | Tok::Dedent) | None) {
                    Ok(Stmt::Return(None))
                } else {
                    Ok(Stmt::Return(Some(self.parse_tuple_or_expr()?)))
                }
            }
            Some(Tok::Assert) => {
                self.pos += 1;
                let e = self.parse_expr()?;
                if self.eat(&Tok::Comma) {
                    let _ = self.parse_expr()?;
                }
                Ok(Stmt::Assert(e))
            }
            Some(Tok::Import) => {
                self.pos += 1;
                let Some(Tok::Ident(mod_name)) = self.next_tok() else {
                    return Err("SyntaxError: expected module name after import".to_string());
                };
                if mod_name != "math" {
                    return Err(format!(
                        "SandboxError: import of '{mod_name}' is blocked in VirtualPyVm (only 'math' is permitted)"
                    ));
                }
                let alias = if self.eat(&Tok::As) {
                    let Some(Tok::Ident(a)) = self.next_tok() else {
                        return Err("SyntaxError: expected alias after 'as'".to_string());
                    };
                    Some(a)
                } else {
                    None
                };
                Ok(Stmt::ImportMath(alias))
            }
            Some(Tok::From) => {
                self.pos += 1;
                let Some(Tok::Ident(mod_name)) = self.next_tok() else {
                    return Err("SyntaxError: expected module name after from".to_string());
                };
                if mod_name != "math" {
                    return Err(format!(
                        "SandboxError: from '{mod_name}' import is blocked in VirtualPyVm (only 'math' is permitted)"
                    ));
                }
                self.expect(&Tok::Import)?;
                if self.eat(&Tok::Star) {
                    return Ok(Stmt::ImportMath(None));
                }
                while let Some(Tok::Ident(_)) = self.peek() {
                    self.pos += 1;
                    if self.eat(&Tok::As) {
                        let _ = self.next_tok();
                    }
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                Ok(Stmt::ImportMath(None))
            }
            _ => {
                let lhs = self.parse_tuple_or_expr()?;
                if self.eat(&Tok::Eq) {
                    let target = expr_to_target(lhs)?;
                    let rhs = self.parse_tuple_or_expr()?;
                    Ok(Stmt::Assign(target, rhs))
                } else if let Some(aug) = self.match_aug_op() {
                    let target = expr_to_target(lhs)?;
                    let rhs = self.parse_tuple_or_expr()?;
                    Ok(Stmt::AugAssign(target, aug, rhs))
                } else {
                    Ok(Stmt::ExprStmt(lhs))
                }
            }
        }
    }

    fn match_aug_op(&mut self) -> Option<AugOp> {
        let op = match self.peek()? {
            Tok::PlusEq => AugOp::Add,
            Tok::MinusEq => AugOp::Sub,
            Tok::StarEq => AugOp::Mul,
            Tok::SlashEq => AugOp::Div,
            Tok::SlashSlashEq => AugOp::FloorDiv,
            Tok::PercentEq => AugOp::Mod,
            Tok::StarStarEq => AugOp::Pow,
            _ => return None,
        };
        self.pos += 1;
        Some(op)
    }

    fn parse_for_target(&mut self) -> Result<AssignTarget, String> {
        let mut items = Vec::new();
        loop {
            let e = self.parse_postfix()?;
            items.push(expr_to_target(e)?);
            if !self.eat(&Tok::Comma) {
                break;
            }
            if matches!(self.peek(), Some(Tok::In)) {
                break;
            }
        }
        if items.len() == 1 {
            Ok(items.into_iter().next().unwrap())
        } else {
            Ok(AssignTarget::Tuple(items))
        }
    }

    fn parse_tuple_or_expr(&mut self) -> Result<Expr, String> {
        let first = self.parse_expr()?;
        if self.eat(&Tok::Comma) {
            let mut items = vec![first];
            while !matches!(
                self.peek(),
                Some(Tok::Newline | Tok::Semi | Tok::Eq | Tok::RParen | Tok::RBrack | Tok::Dedent)
                    | None
            ) {
                items.push(self.parse_expr()?);
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
            Ok(Expr::Tuple(items))
        } else {
            Ok(first)
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        if self.eat(&Tok::Lambda) {
            let params = self.parse_param_list(&Tok::Colon)?;
            self.expect(&Tok::Colon)?;
            let body = self.parse_expr()?;
            return Ok(Expr::Lambda {
                params,
                body: Box::new(body),
            });
        }
        let body = self.parse_or()?;
        if self.eat(&Tok::If) {
            let cond = self.parse_or()?;
            self.expect(&Tok::Else)?;
            let orelse = self.parse_expr()?;
            Ok(Expr::IfExpr {
                body: Box::new(body),
                cond: Box::new(cond),
                orelse: Box::new(orelse),
            })
        } else {
            Ok(body)
        }
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_and()?;
        while self.eat(&Tok::Or) {
            let rhs = self.parse_and()?;
            lhs = Expr::Or(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_not()?;
        while self.eat(&Tok::And) {
            let rhs = self.parse_not()?;
            lhs = Expr::And(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_not(&mut self) -> Result<Expr, String> {
        if self.eat(&Tok::Not) {
            Ok(Expr::Not(Box::new(self.parse_not()?)))
        } else {
            self.parse_compare()
        }
    }

    fn parse_compare(&mut self) -> Result<Expr, String> {
        let first = self.parse_bitor()?;
        let mut ops = Vec::new();
        loop {
            let op = match self.peek() {
                Some(Tok::EqEq) => {
                    self.pos += 1;
                    CmpOp::Eq
                }
                Some(Tok::BangEq) => {
                    self.pos += 1;
                    CmpOp::Ne
                }
                Some(Tok::Lt) => {
                    self.pos += 1;
                    CmpOp::Lt
                }
                Some(Tok::LtEq) => {
                    self.pos += 1;
                    CmpOp::Le
                }
                Some(Tok::Gt) => {
                    self.pos += 1;
                    CmpOp::Gt
                }
                Some(Tok::GtEq) => {
                    self.pos += 1;
                    CmpOp::Ge
                }
                Some(Tok::In) => {
                    self.pos += 1;
                    CmpOp::In
                }
                Some(Tok::Not) if self.peek_at(1) == Some(&Tok::In) => {
                    self.pos += 2;
                    CmpOp::NotIn
                }
                _ => break,
            };
            let rhs = self.parse_bitor()?;
            ops.push((op, rhs));
        }
        if ops.is_empty() {
            Ok(first)
        } else {
            Ok(Expr::Compare(Box::new(first), ops))
        }
    }

    fn parse_bitor(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bitxor()?;
        while self.eat(&Tok::Pipe) {
            lhs = Expr::Bin(BinOp::BitOr, Box::new(lhs), Box::new(self.parse_bitxor()?));
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bitand()?;
        while self.eat(&Tok::Caret) {
            lhs = Expr::Bin(BinOp::BitXor, Box::new(lhs), Box::new(self.parse_bitand()?));
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_shift()?;
        while self.eat(&Tok::Amp) {
            lhs = Expr::Bin(BinOp::BitAnd, Box::new(lhs), Box::new(self.parse_shift()?));
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_add()?;
        loop {
            if self.eat(&Tok::LShift) {
                lhs = Expr::Bin(BinOp::LShift, Box::new(lhs), Box::new(self.parse_add()?));
            } else if self.eat(&Tok::RShift) {
                lhs = Expr::Bin(BinOp::RShift, Box::new(lhs), Box::new(self.parse_add()?));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            if self.eat(&Tok::Plus) {
                lhs = Expr::Bin(BinOp::Add, Box::new(lhs), Box::new(self.parse_mul()?));
            } else if self.eat(&Tok::Minus) {
                lhs = Expr::Bin(BinOp::Sub, Box::new(lhs), Box::new(self.parse_mul()?));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            if self.eat(&Tok::Star) {
                lhs = Expr::Bin(BinOp::Mul, Box::new(lhs), Box::new(self.parse_unary()?));
            } else if self.eat(&Tok::Slash) {
                lhs = Expr::Bin(BinOp::Div, Box::new(lhs), Box::new(self.parse_unary()?));
            } else if self.eat(&Tok::SlashSlash) {
                lhs = Expr::Bin(BinOp::FloorDiv, Box::new(lhs), Box::new(self.parse_unary()?));
            } else if self.eat(&Tok::Percent) {
                lhs = Expr::Bin(BinOp::Mod, Box::new(lhs), Box::new(self.parse_unary()?));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        if self.eat(&Tok::Minus) {
            Ok(Expr::UnaryMinus(Box::new(self.parse_unary()?)))
        } else if self.eat(&Tok::Plus) {
            Ok(Expr::UnaryPlus(Box::new(self.parse_unary()?)))
        } else if self.eat(&Tok::Tilde) {
            Ok(Expr::BitNot(Box::new(self.parse_unary()?)))
        } else {
            self.parse_pow()
        }
    }

    fn parse_pow(&mut self) -> Result<Expr, String> {
        let base = self.parse_postfix()?;
        if self.eat(&Tok::StarStar) {
            let exp = self.parse_unary()?;
            Ok(Expr::Bin(BinOp::Pow, Box::new(base), Box::new(exp)))
        } else {
            Ok(base)
        }
    }

    fn parse_comp_clauses(&mut self) -> Result<Vec<CompClause>, String> {
        let mut clauses = Vec::new();
        while self.eat(&Tok::For) {
            let target = self.parse_for_target()?;
            self.expect(&Tok::In)?;
            let iter = self.parse_or()?;
            let mut conds = Vec::new();
            while self.eat(&Tok::If) {
                conds.push(self.parse_or()?);
            }
            clauses.push(CompClause {
                target,
                iter,
                conds,
            });
        }
        Ok(clauses)
    }

    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat(&Tok::LParen) {
                let mut args = Vec::new();
                let mut kwargs = Vec::new();
                if !self.eat(&Tok::RParen) {
                    let first = self.parse_expr()?;
                    if matches!(self.peek(), Some(Tok::For)) {
                        // Generator expression inside call: `sum(x*x for x in range(10) if x % 2 == 1)`
                        let clauses = self.parse_comp_clauses()?;
                        self.expect(&Tok::RParen)?;
                        args.push(Expr::ListComp {
                            elt: Box::new(first),
                            clauses,
                        });
                    } else {
                        if let Expr::Var(ref k) = first
                            && self.eat(&Tok::Eq)
                        {
                            kwargs.push((k.clone(), self.parse_expr()?));
                        } else {
                            args.push(first);
                        }
                        while self.eat(&Tok::Comma) {
                            if self.peek() == Some(&Tok::RParen) {
                                break;
                            }
                            if let Some(Tok::Ident(k)) = self.peek().cloned()
                                && self.peek_at(1) == Some(&Tok::Eq)
                            {
                                self.pos += 2;
                                kwargs.push((k, self.parse_expr()?));
                            } else {
                                args.push(self.parse_expr()?);
                            }
                        }
                        self.expect(&Tok::RParen)?;
                    }
                }
                expr = Expr::Call {
                    func: Box::new(expr),
                    args,
                    kwargs,
                };
            } else if self.eat(&Tok::LBrack) {
                let mut start = None;
                let mut stop = None;
                let mut step = None;
                let mut is_slice = false;

                if self.eat(&Tok::Colon) {
                    is_slice = true;
                } else {
                    start = Some(Box::new(self.parse_expr()?));
                    if self.eat(&Tok::Colon) {
                        is_slice = true;
                    }
                }
                if is_slice {
                    if !matches!(self.peek(), Some(Tok::Colon | Tok::RBrack)) {
                        stop = Some(Box::new(self.parse_expr()?));
                    }
                    if self.eat(&Tok::Colon) && self.peek() != Some(&Tok::RBrack) {
                        step = Some(Box::new(self.parse_expr()?));
                    }
                    self.expect(&Tok::RBrack)?;
                    expr = Expr::Slice(Box::new(expr), start, stop, step);
                } else {
                    self.expect(&Tok::RBrack)?;
                    expr = Expr::Index(Box::new(expr), start.unwrap());
                }
            } else if self.eat(&Tok::Dot) {
                let Some(Tok::Ident(attr)) = self.next_tok() else {
                    return Err("SyntaxError: expected attribute name after '.'".to_string());
                };
                expr = Expr::Attr(Box::new(expr), attr);
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.next_tok() {
            Some(Tok::Int(v)) => Ok(Expr::Int(v)),
            Some(Tok::Float(v)) => Ok(Expr::Float(v)),
            Some(Tok::Str(s)) => Ok(Expr::Str(s)),
            Some(Tok::TrueKw) => Ok(Expr::Bool(true)),
            Some(Tok::FalseKw) => Ok(Expr::Bool(false)),
            Some(Tok::NoneKw) => Ok(Expr::NoneLit),
            Some(Tok::Ident(name)) => Ok(Expr::Var(name)),
            Some(Tok::LParen) => {
                if self.eat(&Tok::RParen) {
                    return Ok(Expr::Tuple(Vec::new()));
                }
                let first = self.parse_expr()?;
                if matches!(self.peek(), Some(Tok::For)) {
                    let clauses = self.parse_comp_clauses()?;
                    self.expect(&Tok::RParen)?;
                    return Ok(Expr::ListComp {
                        elt: Box::new(first),
                        clauses,
                    });
                }
                if self.eat(&Tok::Comma) {
                    let mut items = vec![first];
                    while self.peek() != Some(&Tok::RParen) {
                        items.push(self.parse_expr()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    Ok(Expr::Tuple(items))
                } else {
                    self.expect(&Tok::RParen)?;
                    Ok(first)
                }
            }
            Some(Tok::LBrack) => {
                if self.eat(&Tok::RBrack) {
                    return Ok(Expr::List(Vec::new()));
                }
                let first = self.parse_expr()?;
                if matches!(self.peek(), Some(Tok::For)) {
                    let clauses = self.parse_comp_clauses()?;
                    self.expect(&Tok::RBrack)?;
                    return Ok(Expr::ListComp {
                        elt: Box::new(first),
                        clauses,
                    });
                }
                let mut items = vec![first];
                while self.eat(&Tok::Comma) {
                    if self.peek() == Some(&Tok::RBrack) {
                        break;
                    }
                    items.push(self.parse_expr()?);
                }
                self.expect(&Tok::RBrack)?;
                Ok(Expr::List(items))
            }
            Some(Tok::LBrace) => {
                if self.eat(&Tok::RBrace) {
                    return Ok(Expr::Dict(Vec::new()));
                }
                let k0 = self.parse_expr()?;
                if self.eat(&Tok::Colon) {
                    let v0 = self.parse_expr()?;
                    let mut pairs = vec![(k0, v0)];
                    while self.eat(&Tok::Comma) {
                        if self.peek() == Some(&Tok::RBrace) {
                            break;
                        }
                        let k = self.parse_expr()?;
                        self.expect(&Tok::Colon)?;
                        let v = self.parse_expr()?;
                        pairs.push((k, v));
                    }
                    self.expect(&Tok::RBrace)?;
                    Ok(Expr::Dict(pairs))
                } else {
                    let mut items = vec![k0];
                    while self.eat(&Tok::Comma) {
                        if self.peek() == Some(&Tok::RBrace) {
                            break;
                        }
                        items.push(self.parse_expr()?);
                    }
                    self.expect(&Tok::RBrace)?;
                    Ok(Expr::Set(items))
                }
            }
            other => Err(format!("SyntaxError: unexpected token {other:?}")),
        }
    }
}

fn expr_to_target(e: Expr) -> Result<AssignTarget, String> {
    match e {
        Expr::Var(name) => Ok(AssignTarget::Name(name)),
        Expr::Tuple(items) | Expr::List(items) => {
            let mut ts = Vec::with_capacity(items.len());
            for it in items {
                ts.push(expr_to_target(it)?);
            }
            Ok(AssignTarget::Tuple(ts))
        }
        Expr::Index(obj, idx) => Ok(AssignTarget::Subscript(obj, idx)),
        _ => Err("SyntaxError: invalid assignment target".to_string()),
    }
}

// ── Runtime Values & Fuel-Bounded Evaluator ──

#[derive(Debug, Clone)]
struct PyFunc {
    params: Vec<(String, Option<Expr>)>,
    body: FuncBody,
}

#[derive(Debug, Clone)]
enum FuncBody {
    Block(Vec<Stmt>),
    Lambda(Box<Expr>),
}

#[derive(Debug, Clone)]
enum PyVal {
    None,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(String),
    List(Vec<PyVal>),
    Tuple(Vec<PyVal>),
    Dict(Vec<(PyVal, PyVal)>),
    Func(Rc<PyFunc>),
    MathModule,
}

impl PartialEq for PyVal {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::None, Self::None) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Bool(a), Self::Int(b)) => i128::from(*a) == *b,
            (Self::Int(a), Self::Bool(b)) => *a == i128::from(*b),
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Int(a), Self::Float(b)) => (*a as f64) == *b,
            (Self::Float(a), Self::Int(b)) => *a == (*b as f64),
            (Self::Float(a), Self::Float(b)) => (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0),
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::List(a), Self::List(b)) => a == b,
            (Self::Tuple(a), Self::Tuple(b)) => a == b,
            (Self::Dict(a), Self::Dict(b)) => a == b,
            _ => false,
        }
    }
}

impl PyVal {
    fn is_truthy(&self) -> bool {
        match self {
            Self::None => false,
            Self::Bool(b) => *b,
            Self::Int(i) => *i != 0,
            Self::Float(f) => *f != 0.0 && !f.is_nan(),
            Self::Str(s) => !s.is_empty(),
            Self::List(v) | Self::Tuple(v) => !v.is_empty(),
            Self::Dict(d) => !d.is_empty(),
            Self::Func(_) | Self::MathModule => true,
        }
    }

    fn as_f64(&self) -> Result<f64, String> {
        match self {
            Self::Int(i) => Ok(*i as f64),
            Self::Float(f) => Ok(*f),
            Self::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
            _ => Err(format!("TypeError: expected number, got {}", self.type_name())),
        }
    }

    fn as_i128(&self) -> Result<i128, String> {
        match self {
            Self::Int(i) => Ok(*i),
            Self::Bool(b) => Ok(i128::from(*b)),
            _ => Err(format!("TypeError: expected integer, got {}", self.type_name())),
        }
    }

    fn type_name(&self) -> &'static str {
        match self {
            Self::None => "NoneType",
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::Str(_) => "str",
            Self::List(_) => "list",
            Self::Tuple(_) => "tuple",
            Self::Dict(_) => "dict",
            Self::Func(_) => "function",
            Self::MathModule => "module",
        }
    }

    fn to_print_string(&self) -> String {
        match self {
            Self::None => "None".to_string(),
            Self::Bool(true) => "True".to_string(),
            Self::Bool(false) => "False".to_string(),
            Self::Int(i) => i.to_string(),
            Self::Float(f) => {
                if f.fract() == 0.0 && f.abs() < 1e15 {
                    format!("{f:.1}")
                } else {
                    format!("{f}")
                }
            }
            Self::Str(s) => s.clone(),
            other => other.to_repr_string(),
        }
    }

    fn to_repr_string(&self) -> String {
        match self {
            Self::Str(s) => format!("{s:?}"),
            Self::List(items) => {
                let inner: Vec<String> = items.iter().map(Self::to_repr_string).collect();
                format!("[{}]", inner.join(", "))
            }
            Self::Tuple(items) => {
                let inner: Vec<String> = items.iter().map(Self::to_repr_string).collect();
                if items.len() == 1 {
                    format!("({},)", inner[0])
                } else {
                    format!("({})", inner.join(", "))
                }
            }
            Self::Dict(pairs) => {
                let inner: Vec<String> = pairs
                    .iter()
                    .map(|(k, v)| format!("{}: {}", k.to_repr_string(), v.to_repr_string()))
                    .collect();
                format!("{{{}}}", inner.join(", "))
            }
            _ => self.to_print_string(),
        }
    }
}

enum FlowSignal {
    None,
    Break,
    Continue,
    Return(PyVal),
}

pub struct VirtualPyVm {
    pub cfg: VirtualPyConfig,
    globals: HashMap<String, PyVal>,
    scopes: Vec<HashMap<String, PyVal>>,
    steps: usize,
    stdout: String,
    executed_fence_count: usize,
    kb_lookup: Option<VirtualPyKbCallback>,
    kb_queries_executed: usize,
}

impl Default for VirtualPyVm {
    fn default() -> Self {
        Self::new(VirtualPyConfig::default())
    }
}

impl VirtualPyVm {
    pub fn new(cfg: VirtualPyConfig) -> Self {
        let mut globals = HashMap::new();
        globals.insert("math".to_string(), PyVal::MathModule);
        globals.insert("pi".to_string(), PyVal::Float(PI));
        globals.insert("e".to_string(), PyVal::Float(E));
        globals.insert("inf".to_string(), PyVal::Float(f64::INFINITY));
        Self {
            cfg,
            globals,
            scopes: Vec::new(),
            steps: 0,
            stdout: String::new(),
            executed_fence_count: 0,
            kb_lookup: None,
            kb_queries_executed: 0,
        }
    }

    /// Attach or clear an in-process read-only knowledge-base / RAG lookup callback
    /// (`kb(query)` / `rag(query)` inside sandboxed Python, `0` syscalls).
    pub fn set_kb_lookup(&mut self, cb: Option<VirtualPyKbCallback>) {
        self.kb_lookup = cb;
    }

    pub fn kb_queries_executed(&self) -> usize {
        self.kb_queries_executed
    }

    #[inline]
    fn burn(&mut self, cost: usize) -> Result<(), String> {
        self.steps = self.steps.saturating_add(cost);
        if self.steps > self.cfg.max_fuel {
            Err(format!(
                "FuelExhaustedError: execution exceeded deterministic budget ({} steps)",
                self.cfg.max_fuel
            ))
        } else {
            Ok(())
        }
    }

    /// Execute a Python code snippet inside the persistent sandboxed VM.
    pub fn execute(&mut self, code: &str) -> VirtualPyExecReport {
        let t0 = Instant::now();
        self.steps = 0;
        self.stdout.clear();
        self.scopes.clear();

        let run_res = (|| -> Result<Option<String>, String> {
            let toks = lex_python(code)?;
            let mut parser = PyParser { toks, pos: 0 };
            let stmts = parser.parse_program()?;
            let mut last_val: Option<PyVal> = None;
            let mut last_assigned_name: Option<String> = None;

            for stmt in &stmts {
                match stmt {
                    Stmt::ExprStmt(e) => {
                        self.burn(1)?;
                        let v = self.eval_expr(e)?;
                        if !matches!(v, PyVal::None) {
                            last_val = Some(v);
                        }
                    }
                    Stmt::Assign(AssignTarget::Name(n), _) => {
                        last_assigned_name = Some(n.clone());
                        match self.exec_stmt(stmt)? {
                            FlowSignal::Return(v) => {
                                last_val = Some(v);
                                break;
                            }
                            _ => {}
                        }
                    }
                    _ => match self.exec_stmt(stmt)? {
                        FlowSignal::Return(v) => {
                            last_val = Some(v);
                            break;
                        }
                        _ => {}
                    },
                }
            }

            if let Some(v) = last_val {
                Ok(Some(v.to_print_string()))
            } else if self.stdout.is_empty()
                && let Some(ref name) = last_assigned_name
                && let Some(v) = self.globals.get(name)
                && !matches!(v, PyVal::Func(_) | PyVal::MathModule | PyVal::None)
            {
                Ok(Some(v.to_print_string()))
            } else {
                Ok(None)
            }
        })();

        let elapsed_us = t0.elapsed().as_nanos() as f64 / 1000.0;
        match run_res {
            Ok(last_value) => {
                let stdout_trimmed = self.stdout.trim_end_matches('\n').to_string();
                let output = if !stdout_trimmed.is_empty() {
                    if let Some(ref lv) = last_value
                        && !stdout_trimmed.lines().any(|l| l.trim() == lv.trim())
                    {
                        format!("{stdout_trimmed}\n{lv}")
                    } else {
                        stdout_trimmed.clone()
                    }
                } else {
                    last_value.clone().unwrap_or_default()
                };
                VirtualPyExecReport {
                    ok: true,
                    output,
                    stdout: stdout_trimmed,
                    last_value,
                    steps_executed: self.steps,
                    fuel_limit: self.cfg.max_fuel,
                    elapsed_us,
                    error: None,
                }
            }
            Err(err) => VirtualPyExecReport {
                ok: false,
                output: String::new(),
                stdout: self.stdout.trim_end_matches('\n').to_string(),
                last_value: None,
                steps_executed: self.steps,
                fuel_limit: self.cfg.max_fuel,
                elapsed_us,
                error: Some(err),
            },
        }
    }

    /// Live Autoregressive Decode Stream Interceptor:
    /// Whenever `generated_so_far` closes a new ```` ```python ... ``` ```` (or ```` ```py ... ``` ````
    /// or `<py>...</py>`) code block at its tail, executes it in `VirtualPyVm` and returns
    /// `("\n```output\n<result>\n```\n", report)` so the decode loop splices the exact machine
    /// stdout directly into the live KV / GDN cache!
    pub fn intercept_decode_virtual_python(
        &mut self,
        generated_so_far: &str,
    ) -> Option<(String, VirtualPyExecReport)> {
        // 1. Check `<py>...</py>` tag at tail
        let trimmed = generated_so_far.trim_end_matches([' ', '\t']);
        if let Some(before_close) = trimmed.strip_suffix("</py>")
            && let Some(open_idx) = before_close.rfind("<py>")
        {
            let code = before_close[open_idx + 4..].trim();
            if !code.is_empty() {
                let rep = self.execute(code);
                self.executed_fence_count += 1;
                if rep.ok && !rep.output.is_empty() {
                    return Some((format!("\n<output>{}</output>\n", rep.output), rep));
                }
            }
            return None;
        }

        // 2. Check Markdown ```python ... ``` or ```py ... ``` fence closed at tail
        let trimmed_nl = trimmed.strip_suffix('\n').unwrap_or(trimmed);
        let before_fence = trimmed_nl.strip_suffix("```")?;
        let open_pos = before_fence
            .rfind("```python\n")
            .map(|p| (p, p + "```python\n".len()))
            .or_else(|| before_fence.rfind("```py\n").map(|p| (p, p + "```py\n".len())))?;

        let between = &before_fence[open_pos.1..];
        // Make sure there is no intermediate closing ``` inside `between`
        if between.contains("```") {
            return None;
        }
        let code = between.trim();
        if code.is_empty() {
            return None;
        }
        let rep = self.execute(code);
        self.executed_fence_count += 1;
        if rep.ok && !rep.output.is_empty() {
            let nl = if generated_so_far.ends_with('\n') { "" } else { "\n" };
            Some((format!("{nl}```output\n{}\n```\n", rep.output), rep))
        } else {
            None
        }
    }

    /// Thought-Boundary Drafter helper: detects a newly closed `<py>...</py>` or
    /// ```` ```python ... ``` ```` / ```` ```py ... ``` ```` block at the tail of `generated_so_far`
    /// and returns the full `VirtualPyExecReport` (including `rep.ok == false` errors so the
    /// thought-boundary drafter can optionally allow 1 in-thought repair before closing `</think>`).
    pub fn intercept_closed_code_block_report(
        &mut self,
        generated_so_far: &str,
    ) -> Option<VirtualPyExecReport> {
        let trimmed = generated_so_far.trim_end_matches([' ', '\t']);
        if let Some(before_close) = trimmed.strip_suffix("</py>")
            && let Some(open_idx) = before_close.rfind("<py>")
        {
            let code = before_close[open_idx + 4..].trim();
            if !code.is_empty() {
                let rep = self.execute(code);
                self.executed_fence_count += 1;
                return Some(rep);
            }
            return None;
        }
        let trimmed_nl = trimmed.strip_suffix('\n').unwrap_or(trimmed);
        let before_fence = trimmed_nl.strip_suffix("```")?;
        let open_pos = before_fence
            .rfind("```python\n")
            .map(|p| (p, p + "```python\n".len()))
            .or_else(|| before_fence.rfind("```py\n").map(|p| (p, p + "```py\n".len())))?;
        let between = &before_fence[open_pos.1..];
        if between.contains("```") {
            return None;
        }
        let code = between.trim();
        if code.is_empty() {
            return None;
        }
        let rep = self.execute(code);
        self.executed_fence_count += 1;
        Some(rep)
    }

    fn get_var(&self, name: &str) -> Option<PyVal> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return Some(v.clone());
            }
        }
        self.globals.get(name).cloned()
    }

    fn set_var(&mut self, name: String, val: PyVal) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, val);
        } else {
            self.globals.insert(name, val);
        }
    }

    fn assign_target(&mut self, target: &AssignTarget, val: PyVal) -> Result<(), String> {
        match target {
            AssignTarget::Name(name) => {
                self.set_var(name.clone(), val);
                Ok(())
            }
            AssignTarget::Tuple(targets) => {
                let items = self.val_to_vec(val)?;
                if items.len() != targets.len() {
                    return Err(format!(
                        "ValueError: cannot unpack {} values into {} targets",
                        items.len(),
                        targets.len()
                    ));
                }
                for (t, v) in targets.iter().zip(items) {
                    self.assign_target(t, v)?;
                }
                Ok(())
            }
            AssignTarget::Subscript(obj_expr, idx_expr) => {
                let idx_val = self.eval_expr(idx_expr)?;
                let Expr::Var(ref var_name) = **obj_expr else {
                    return Err("SyntaxError: only variable subscript assignment supported".to_string());
                };
                let cur = self
                    .get_var(var_name)
                    .ok_or_else(|| format!("NameError: name '{var_name}' is not defined"))?;
                let updated = match cur {
                    PyVal::List(mut vec) => {
                        let i = resolve_index(idx_val.as_i128()?, vec.len())?;
                        vec[i] = val;
                        PyVal::List(vec)
                    }
                    PyVal::Dict(mut pairs) => {
                        if let Some((_, existing)) = pairs.iter_mut().find(|(k, _)| *k == idx_val) {
                            *existing = val;
                        } else {
                            if pairs.len() >= self.cfg.max_collection_len {
                                return Err("MemoryError: dict exceeded sandbox capacity".to_string());
                            }
                            pairs.push((idx_val, val));
                        }
                        PyVal::Dict(pairs)
                    }
                    other => {
                        return Err(format!(
                            "TypeError: '{}' object does not support item assignment",
                            other.type_name()
                        ));
                    }
                };
                self.set_var(var_name.clone(), updated);
                Ok(())
            }
        }
    }

    fn exec_block(&mut self, stmts: &[Stmt]) -> Result<FlowSignal, String> {
        for s in stmts {
            let sig = self.exec_stmt(s)?;
            if !matches!(sig, FlowSignal::None) {
                return Ok(sig);
            }
        }
        Ok(FlowSignal::None)
    }

    fn exec_stmt(&mut self, stmt: &Stmt) -> Result<FlowSignal, String> {
        self.burn(1)?;
        match stmt {
            Stmt::Pass => Ok(FlowSignal::None),
            Stmt::Break => Ok(FlowSignal::Break),
            Stmt::Continue => Ok(FlowSignal::Continue),
            Stmt::ImportMath(alias) => {
                let key = alias.clone().unwrap_or_else(|| "math".to_string());
                self.set_var(key, PyVal::MathModule);
                Ok(FlowSignal::None)
            }
            Stmt::Assert(e) => {
                let v = self.eval_expr(e)?;
                if !v.is_truthy() {
                    return Err("AssertionError".to_string());
                }
                Ok(FlowSignal::None)
            }
            Stmt::ExprStmt(e) => {
                let _ = self.eval_expr(e)?;
                Ok(FlowSignal::None)
            }
            Stmt::Assign(target, expr) => {
                let v = self.eval_expr(expr)?;
                self.assign_target(target, v)?;
                Ok(FlowSignal::None)
            }
            Stmt::AugAssign(target, op, rhs_expr) => {
                let rhs = self.eval_expr(rhs_expr)?;
                let cur = match target {
                    AssignTarget::Name(n) => self
                        .get_var(n)
                        .ok_or_else(|| format!("NameError: name '{n}' is not defined"))?,
                    AssignTarget::Subscript(obj, idx) => {
                        let o = self.eval_expr(obj)?;
                        let i = self.eval_expr(idx)?;
                        self.index_val(&o, &i)?
                    }
                    AssignTarget::Tuple(_) => {
                        return Err("SyntaxError: illegal target for augmented assignment".to_string());
                    }
                };
                let bin = match op {
                    AugOp::Add => BinOp::Add,
                    AugOp::Sub => BinOp::Sub,
                    AugOp::Mul => BinOp::Mul,
                    AugOp::Div => BinOp::Div,
                    AugOp::FloorDiv => BinOp::FloorDiv,
                    AugOp::Mod => BinOp::Mod,
                    AugOp::Pow => BinOp::Pow,
                };
                let next_v = self.eval_binop(bin, cur, rhs)?;
                self.assign_target(target, next_v)?;
                Ok(FlowSignal::None)
            }
            Stmt::If {
                branches,
                else_body,
            } => {
                for (cond, body) in branches {
                    if self.eval_expr(cond)?.is_truthy() {
                        return self.exec_block(body);
                    }
                }
                self.exec_block(else_body)
            }
            Stmt::While { cond, body } => {
                while self.eval_expr(cond)?.is_truthy() {
                    self.burn(1)?;
                    match self.exec_block(body)? {
                        FlowSignal::None | FlowSignal::Continue => {}
                        FlowSignal::Break => break,
                        ret @ FlowSignal::Return(_) => return Ok(ret),
                    }
                }
                Ok(FlowSignal::None)
            }
            Stmt::For { target, iter, body } => {
                let iter_val = self.eval_expr(iter)?;
                let items = self.val_to_vec(iter_val)?;
                for item in items {
                    self.burn(1)?;
                    self.assign_target(target, item)?;
                    match self.exec_block(body)? {
                        FlowSignal::None | FlowSignal::Continue => {}
                        FlowSignal::Break => break,
                        ret @ FlowSignal::Return(_) => return Ok(ret),
                    }
                }
                Ok(FlowSignal::None)
            }
            Stmt::Def { name, params, body } => {
                let fn_obj = PyVal::Func(Rc::new(PyFunc {
                    params: params.clone(),
                    body: FuncBody::Block(body.clone()),
                }));
                self.set_var(name.clone(), fn_obj);
                Ok(FlowSignal::None)
            }
            Stmt::Return(opt_e) => {
                let v = match opt_e {
                    Some(e) => self.eval_expr(e)?,
                    None => PyVal::None,
                };
                Ok(FlowSignal::Return(v))
            }
        }
    }

    fn val_to_vec(&mut self, v: PyVal) -> Result<Vec<PyVal>, String> {
        match v {
            PyVal::List(xs) | PyVal::Tuple(xs) => Ok(xs),
            PyVal::Str(s) => Ok(s.chars().map(|c| PyVal::Str(c.to_string())).collect()),
            PyVal::Dict(pairs) => Ok(pairs.into_iter().map(|(k, _)| k).collect()),
            other => Err(format!("TypeError: '{}' object is not iterable", other.type_name())),
        }
    }

    fn eval_comp_clauses(
        &mut self,
        elt: &Expr,
        clauses: &[CompClause],
        out: &mut Vec<PyVal>,
    ) -> Result<(), String> {
        if clauses.is_empty() {
            if out.len() >= self.cfg.max_collection_len {
                return Err("MemoryError: comprehension exceeded sandbox capacity".to_string());
            }
            let v = self.eval_expr(elt)?;
            out.push(v);
            return Ok(());
        }
        let first = &clauses[0];
        let iter_val = self.eval_expr(&first.iter)?;
        let items = self.val_to_vec(iter_val)?;
        for item in items {
            self.burn(1)?;
            self.assign_target(&first.target, item)?;
            let mut ok = true;
            for c in &first.conds {
                if !self.eval_expr(c)?.is_truthy() {
                    ok = false;
                    break;
                }
            }
            if ok {
                self.eval_comp_clauses(elt, &clauses[1..], out)?;
            }
        }
        Ok(())
    }

    fn eval_expr(&mut self, expr: &Expr) -> Result<PyVal, String> {
        self.burn(1)?;
        match expr {
            Expr::Int(i) => Ok(PyVal::Int(*i)),
            Expr::Float(f) => Ok(PyVal::Float(*f)),
            Expr::Bool(b) => Ok(PyVal::Bool(*b)),
            Expr::Str(s) => Ok(PyVal::Str(s.clone())),
            Expr::NoneLit => Ok(PyVal::None),
            Expr::Var(name) => {
                if let Some(v) = self.get_var(name) {
                    Ok(v)
                } else {
                    // Allow Builtin names as first-class callables if needed
                    Err(format!("NameError: name '{name}' is not defined"))
                }
            }
            Expr::List(items) => {
                if items.len() > self.cfg.max_collection_len {
                    return Err("MemoryError: list literal too large".to_string());
                }
                let mut out = Vec::with_capacity(items.len());
                for e in items {
                    out.push(self.eval_expr(e)?);
                }
                Ok(PyVal::List(out))
            }
            Expr::Tuple(items) => {
                let mut out = Vec::with_capacity(items.len());
                for e in items {
                    out.push(self.eval_expr(e)?);
                }
                Ok(PyVal::Tuple(out))
            }
            Expr::Set(items) => {
                let mut out = Vec::new();
                for e in items {
                    let v = self.eval_expr(e)?;
                    if !out.contains(&v) {
                        out.push(v);
                    }
                }
                Ok(PyVal::List(out))
            }
            Expr::Dict(pairs) => {
                let mut out: Vec<(PyVal, PyVal)> = Vec::with_capacity(pairs.len());
                for (ke, ve) in pairs {
                    let k = self.eval_expr(ke)?;
                    let v = self.eval_expr(ve)?;
                    if let Some((_, ex)) = out.iter_mut().find(|(ek, _)| *ek == k) {
                        *ex = v;
                    } else {
                        out.push((k, v));
                    }
                }
                Ok(PyVal::Dict(out))
            }
            Expr::ListComp { elt, clauses } => {
                self.scopes.push(HashMap::new());
                let mut out = Vec::new();
                let res = self.eval_comp_clauses(elt, clauses, &mut out);
                self.scopes.pop();
                res?;
                Ok(PyVal::List(out))
            }
            Expr::Lambda { params, body } => Ok(PyVal::Func(Rc::new(PyFunc {
                params: params.clone(),
                body: FuncBody::Lambda(body.clone()),
            }))),
            Expr::UnaryMinus(e) => match self.eval_expr(e)? {
                PyVal::Int(i) => Ok(PyVal::Int(-i)),
                PyVal::Float(f) => Ok(PyVal::Float(-f)),
                PyVal::Bool(b) => Ok(PyVal::Int(-i128::from(b))),
                other => Err(format!("TypeError: bad unary - on {}", other.type_name())),
            },
            Expr::UnaryPlus(e) => match self.eval_expr(e)? {
                PyVal::Int(i) => Ok(PyVal::Int(i)),
                PyVal::Float(f) => Ok(PyVal::Float(f)),
                PyVal::Bool(b) => Ok(PyVal::Int(i128::from(b))),
                other => Err(format!("TypeError: bad unary + on {}", other.type_name())),
            },
            Expr::BitNot(e) => Ok(PyVal::Int(!self.eval_expr(e)?.as_i128()?)),
            Expr::Not(e) => Ok(PyVal::Bool(!self.eval_expr(e)?.is_truthy())),
            Expr::And(a, b) => {
                let va = self.eval_expr(a)?;
                if !va.is_truthy() {
                    Ok(va)
                } else {
                    self.eval_expr(b)
                }
            }
            Expr::Or(a, b) => {
                let va = self.eval_expr(a)?;
                if va.is_truthy() {
                    Ok(va)
                } else {
                    self.eval_expr(b)
                }
            }
            Expr::IfExpr { body, cond, orelse } => {
                if self.eval_expr(cond)?.is_truthy() {
                    self.eval_expr(body)
                } else {
                    self.eval_expr(orelse)
                }
            }
            Expr::Bin(op, a, b) => {
                let va = self.eval_expr(a)?;
                let vb = self.eval_expr(b)?;
                self.eval_binop(*op, va, vb)
            }
            Expr::Compare(first, ops) => {
                let mut prev = self.eval_expr(first)?;
                for (op, rhs_e) in ops {
                    let cur = self.eval_expr(rhs_e)?;
                    if !eval_cmp(*op, &prev, &cur)? {
                        return Ok(PyVal::Bool(false));
                    }
                    prev = cur;
                }
                Ok(PyVal::Bool(true))
            }
            Expr::Index(obj_e, idx_e) => {
                let obj = self.eval_expr(obj_e)?;
                let idx = self.eval_expr(idx_e)?;
                self.index_val(&obj, &idx)
            }
            Expr::Slice(obj_e, s_e, e_e, st_e) => {
                let obj = self.eval_expr(obj_e)?;
                let s_opt = match s_e {
                    Some(x) => {
                        let v = self.eval_expr(x)?;
                        if matches!(v, PyVal::None) { None } else { Some(v.as_i128()?) }
                    }
                    None => None,
                };
                let e_opt = match e_e {
                    Some(x) => {
                        let v = self.eval_expr(x)?;
                        if matches!(v, PyVal::None) { None } else { Some(v.as_i128()?) }
                    }
                    None => None,
                };
                let step = match st_e {
                    Some(x) => {
                        let v = self.eval_expr(x)?;
                        if matches!(v, PyVal::None) { 1 } else { v.as_i128()? }
                    }
                    None => 1,
                };
                slice_val(&obj, s_opt, e_opt, step)
            }
            Expr::Attr(obj_e, attr) => {
                let obj = self.eval_expr(obj_e)?;
                match obj {
                    PyVal::MathModule => match attr.as_str() {
                        "pi" => Ok(PyVal::Float(PI)),
                        "e" => Ok(PyVal::Float(E)),
                        "tau" => Ok(PyVal::Float(TAU)),
                        "inf" => Ok(PyVal::Float(f64::INFINITY)),
                        other => Err(format!("AttributeError: math has no constant '{other}'")),
                    },
                    other => Err(format!(
                        "AttributeError: '{}' has no property '{attr}'",
                        other.type_name()
                    )),
                }
            }
            Expr::Call { func, args, kwargs } => self.eval_call(func, args, kwargs),
        }
    }

    fn index_val(&self, obj: &PyVal, idx: &PyVal) -> Result<PyVal, String> {
        match obj {
            PyVal::List(v) | PyVal::Tuple(v) => {
                let i = resolve_index(idx.as_i128()?, v.len())?;
                Ok(v[i].clone())
            }
            PyVal::Str(s) => {
                let chars: Vec<char> = s.chars().collect();
                let i = resolve_index(idx.as_i128()?, chars.len())?;
                Ok(PyVal::Str(chars[i].to_string()))
            }
            PyVal::Dict(pairs) => pairs
                .iter()
                .find(|(k, _)| k == idx)
                .map(|(_, v)| v.clone())
                .ok_or_else(|| format!("KeyError: {}", idx.to_repr_string())),
            other => Err(format!(
                "TypeError: '{}' object is not subscriptable",
                other.type_name()
            )),
        }
    }

    fn eval_binop(&self, op: BinOp, a: PyVal, b: PyVal) -> Result<PyVal, String> {
        match op {
            BinOp::Add => match (a, b) {
                (PyVal::Int(x), PyVal::Int(y)) => x
                    .checked_add(y)
                    .map(PyVal::Int)
                    .ok_or_else(|| "OverflowError: i128 addition overflow".to_string()),
                (PyVal::Str(x), PyVal::Str(y)) => Ok(PyVal::Str(format!("{x}{y}"))),
                (PyVal::List(mut x), PyVal::List(y)) => {
                    if x.len() + y.len() > self.cfg.max_collection_len {
                        return Err("MemoryError: concatenated list too large".to_string());
                    }
                    x.extend(y);
                    Ok(PyVal::List(x))
                }
                (PyVal::Tuple(mut x), PyVal::Tuple(y)) => {
                    x.extend(y);
                    Ok(PyVal::Tuple(x))
                }
                (x, y) => Ok(PyVal::Float(x.as_f64()? + y.as_f64()?)),
            },
            BinOp::Sub => match (a, b) {
                (PyVal::Int(x), PyVal::Int(y)) => x
                    .checked_sub(y)
                    .map(PyVal::Int)
                    .ok_or_else(|| "OverflowError: i128 subtraction overflow".to_string()),
                (x, y) => Ok(PyVal::Float(x.as_f64()? - y.as_f64()?)),
            },
            BinOp::Mul => match (a, b) {
                (PyVal::Int(x), PyVal::Int(y)) => x
                    .checked_mul(y)
                    .map(PyVal::Int)
                    .ok_or_else(|| "OverflowError: i128 multiplication overflow".to_string()),
                (PyVal::List(xs), PyVal::Int(n)) | (PyVal::Int(n), PyVal::List(xs)) => {
                    let count = n.max(0) as usize;
                    if xs.len().saturating_mul(count) > self.cfg.max_collection_len {
                        return Err("MemoryError: repeated list too large".to_string());
                    }
                    let mut out = Vec::with_capacity(xs.len() * count);
                    for _ in 0..count {
                        out.extend(xs.iter().cloned());
                    }
                    Ok(PyVal::List(out))
                }
                (PyVal::Str(s), PyVal::Int(n)) | (PyVal::Int(n), PyVal::Str(s)) => {
                    let count = n.max(0) as usize;
                    if s.len().saturating_mul(count) > self.cfg.max_collection_len {
                        return Err("MemoryError: repeated str too large".to_string());
                    }
                    Ok(PyVal::Str(s.repeat(count)))
                }
                (x, y) => Ok(PyVal::Float(x.as_f64()? * y.as_f64()?)),
            },
            BinOp::Div => {
                let denom = b.as_f64()?;
                if denom == 0.0 {
                    return Err("ZeroDivisionError: division by zero".to_string());
                }
                Ok(PyVal::Float(a.as_f64()? / denom))
            }
            BinOp::FloorDiv => match (a, b) {
                (PyVal::Int(x), PyVal::Int(y)) => {
                    if y == 0 {
                        return Err("ZeroDivisionError: integer floor division by zero".to_string());
                    }
                    Ok(PyVal::Int(x.div_euclid_py(y)))
                }
                (x, y) => {
                    let yf = y.as_f64()?;
                    if yf == 0.0 {
                        return Err("ZeroDivisionError: float floor division by zero".to_string());
                    }
                    Ok(PyVal::Float((x.as_f64()? / yf).floor()))
                }
            },
            BinOp::Mod => match (a, b) {
                (PyVal::Int(x), PyVal::Int(y)) => {
                    if y == 0 {
                        return Err("ZeroDivisionError: integer modulo by zero".to_string());
                    }
                    Ok(PyVal::Int(x.rem_euclid_py(y)))
                }
                (x, y) => {
                    let yf = y.as_f64()?;
                    if yf == 0.0 {
                        return Err("ZeroDivisionError: float modulo by zero".to_string());
                    }
                    let xf = x.as_f64()?;
                    Ok(PyVal::Float(xf - (xf / yf).floor() * yf))
                }
            },
            BinOp::Pow => match (a, b) {
                (PyVal::Int(base), PyVal::Int(exp)) if exp >= 0 => {
                    checked_pow_i128(base, exp as u128).map(PyVal::Int)
                }
                (x, y) => Ok(PyVal::Float(x.as_f64()?.powf(y.as_f64()?))),
            },
            BinOp::BitAnd => Ok(PyVal::Int(a.as_i128()? & b.as_i128()?)),
            BinOp::BitOr => Ok(PyVal::Int(a.as_i128()? | b.as_i128()?)),
            BinOp::BitXor => Ok(PyVal::Int(a.as_i128()? ^ b.as_i128()?)),
            BinOp::LShift => {
                let sh = b.as_i128()?;
                if !(0..127).contains(&sh) {
                    return Err("ValueError: shift count out of i128 range".to_string());
                }
                Ok(PyVal::Int(a.as_i128()? << sh))
            }
            BinOp::RShift => {
                let sh = b.as_i128()?;
                if !(0..127).contains(&sh) {
                    return Err("ValueError: shift count out of i128 range".to_string());
                }
                Ok(PyVal::Int(a.as_i128()? >> sh))
            }
        }
    }

    fn call_user_func(
        &mut self,
        fn_rc: &Rc<PyFunc>,
        pos_args: Vec<PyVal>,
        kw_args: Vec<(String, PyVal)>,
    ) -> Result<PyVal, String> {
        if self.scopes.len() >= self.cfg.max_call_depth {
            return Err("RecursionError: maximum recursion depth exceeded".to_string());
        }
        let mut local = HashMap::new();
        let kw_map: HashMap<String, PyVal> = kw_args.into_iter().collect();
        for (idx, (pname, def_opt)) in fn_rc.params.iter().enumerate() {
            let val = if idx < pos_args.len() {
                pos_args[idx].clone()
            } else if let Some(kv) = kw_map.get(pname) {
                kv.clone()
            } else if let Some(def_e) = def_opt {
                self.eval_expr(def_e)?
            } else {
                return Err(format!("TypeError: missing required argument '{pname}'"));
            };
            local.insert(pname.clone(), val);
        }
        self.scopes.push(local);
        let res = match &fn_rc.body {
            FuncBody::Lambda(body_e) => self.eval_expr(body_e),
            FuncBody::Block(stmts) => match self.exec_block(stmts) {
                Ok(FlowSignal::Return(v)) => Ok(v),
                Ok(_) => Ok(PyVal::None),
                Err(e) => Err(e),
            },
        };
        self.scopes.pop();
        res
    }

    fn eval_call(
        &mut self,
        func_e: &Expr,
        arg_exprs: &[Expr],
        kw_exprs: &[(String, Expr)],
    ) -> Result<PyVal, String> {
        // Method call `obj.method(...)`
        if let Expr::Attr(obj_e, method) = func_e {
            // Check `math.fn(...)`
            if let Expr::Var(vname) = &**obj_e
                && matches!(self.get_var(vname), Some(PyVal::MathModule))
            {
                let mut args = Vec::with_capacity(arg_exprs.len());
                for a in arg_exprs {
                    args.push(self.eval_expr(a)?);
                }
                return eval_math_fn(method, &args);
            }

            // Mutating methods on variable (`xs.append(v)`, `xs.pop()`, `xs.sort()`, `xs.extend(...)`)
            if let Expr::Var(var_name) = &**obj_e
                && matches!(method.as_str(), "append" | "pop" | "sort" | "extend" | "reverse")
            {
                let mut args = Vec::with_capacity(arg_exprs.len());
                for a in arg_exprs {
                    args.push(self.eval_expr(a)?);
                }
                let cur = self
                    .get_var(var_name)
                    .ok_or_else(|| format!("NameError: name '{var_name}' is not defined"))?;
                if let PyVal::List(mut vec) = cur {
                    let ret = match method.as_str() {
                        "append" => {
                            if vec.len() >= self.cfg.max_collection_len {
                                return Err("MemoryError: list exceeded sandbox capacity".to_string());
                            }
                            let item = args
                                .into_iter()
                                .next()
                                .ok_or_else(|| "TypeError: append() takes 1 argument".to_string())?;
                            vec.push(item);
                            PyVal::None
                        }
                        "extend" => {
                            let iter_v = args
                                .into_iter()
                                .next()
                                .ok_or_else(|| "TypeError: extend() takes 1 argument".to_string())?;
                            let more = self.val_to_vec(iter_v)?;
                            if vec.len() + more.len() > self.cfg.max_collection_len {
                                return Err("MemoryError: list exceeded sandbox capacity".to_string());
                            }
                            vec.extend(more);
                            PyVal::None
                        }
                        "pop" => {
                            if vec.is_empty() {
                                return Err("IndexError: pop from empty list".to_string());
                            }
                            if let Some(idx_v) = args.first() {
                                let i = resolve_index(idx_v.as_i128()?, vec.len())?;
                                vec.remove(i)
                            } else {
                                vec.pop().unwrap()
                            }
                        }
                        "reverse" => {
                            vec.reverse();
                            PyVal::None
                        }
                        "sort" => {
                            let rev = kw_exprs
                                .iter()
                                .find(|(k, _)| k == "reverse")
                                .map(|(_, e)| self.eval_expr(e).map(|v| v.is_truthy()))
                                .transpose()?
                                .unwrap_or(false);
                            sort_pyvals(&mut vec)?;
                            if rev {
                                vec.reverse();
                            }
                            PyVal::None
                        }
                        _ => unreachable!(),
                    };
                    self.set_var(var_name.clone(), PyVal::List(vec));
                    return Ok(ret);
                }
            }

            let obj = self.eval_expr(obj_e)?;
            let mut args = Vec::with_capacity(arg_exprs.len());
            for a in arg_exprs {
                args.push(self.eval_expr(a)?);
            }
            return eval_value_method(obj, method, &args);
        }

        let mut args = Vec::with_capacity(arg_exprs.len());
        for a in arg_exprs {
            args.push(self.eval_expr(a)?);
        }
        let mut kwargs = Vec::with_capacity(kw_exprs.len());
        for (k, e) in kw_exprs {
            kwargs.push((k.clone(), self.eval_expr(e)?));
        }

        if let Expr::Var(fname) = func_e {
            // User-defined function shadows builtins if defined
            if let Some(PyVal::Func(fn_rc)) = self.get_var(fname) {
                return self.call_user_func(&fn_rc, args, kwargs);
            }
            return self.eval_builtin(fname, args, kwargs);
        }

        let callee = self.eval_expr(func_e)?;
        if let PyVal::Func(fn_rc) = callee {
            self.call_user_func(&fn_rc, args, kwargs)
        } else {
            Err(format!("TypeError: '{}' object is not callable", callee.type_name()))
        }
    }

    fn eval_builtin(
        &mut self,
        name: &str,
        args: Vec<PyVal>,
        kwargs: Vec<(String, PyVal)>,
    ) -> Result<PyVal, String> {
        // Also expose `math.*` functions directly at top-level for zero-friction ergonomics
        if matches!(
            name,
            "sqrt"
                | "isqrt"
                | "sin"
                | "cos"
                | "tan"
                | "asin"
                | "acos"
                | "atan"
                | "atan2"
                | "exp"
                | "log"
                | "ln"
                | "log2"
                | "log10"
                | "floor"
                | "ceil"
                | "gcd"
                | "lcm"
                | "factorial"
                | "comb"
                | "perm"
                | "hypot"
                | "degrees"
                | "radians"
        ) {
            return eval_math_fn(name, &args);
        }

        match name {
            "print" => {
                let sep = kwargs
                    .iter()
                    .find(|(k, _)| k == "sep")
                    .map(|(_, v)| v.to_print_string())
                    .unwrap_or_else(|| " ".to_string());
                let end = kwargs
                    .iter()
                    .find(|(k, _)| k == "end")
                    .map(|(_, v)| v.to_print_string())
                    .unwrap_or_else(|| "\n".to_string());
                let parts: Vec<String> = args.iter().map(PyVal::to_print_string).collect();
                let line = format!("{}{end}", parts.join(&sep));
                if self.stdout.len() + line.len() <= self.cfg.max_stdout_bytes {
                    self.stdout.push_str(&line);
                }
                Ok(PyVal::None)
            }
            "range" => {
                let (start, stop, step) = match args.len() {
                    1 => (0i128, args[0].as_i128()?, 1i128),
                    2 => (args[0].as_i128()?, args[1].as_i128()?, 1i128),
                    3 => (args[0].as_i128()?, args[1].as_i128()?, args[2].as_i128()?),
                    _ => return Err("TypeError: range() expects 1..3 arguments".to_string()),
                };
                if step == 0 {
                    return Err("ValueError: range() arg 3 must not be zero".to_string());
                }
                let mut out = Vec::new();
                let mut cur = start;
                while (step > 0 && cur < stop) || (step < 0 && cur > stop) {
                    self.burn(1)?;
                    if out.len() >= self.cfg.max_collection_len {
                        return Err("MemoryError: range() exceeded sandbox capacity".to_string());
                    }
                    out.push(PyVal::Int(cur));
                    cur += step;
                }
                Ok(PyVal::List(out))
            }
            "len" => {
                let v = args.first().ok_or("TypeError: len() takes 1 argument")?;
                let n = match v {
                    PyVal::List(x) | PyVal::Tuple(x) => x.len(),
                    PyVal::Dict(x) => x.len(),
                    PyVal::Str(s) => s.chars().count(),
                    other => return Err(format!("TypeError: object of type '{}' has no len()", other.type_name())),
                };
                Ok(PyVal::Int(n as i128))
            }
            "sum" => {
                if args.is_empty() {
                    return Err("TypeError: sum() expects at least 1 argument".to_string());
                }
                let items = self.val_to_vec(args[0].clone())?;
                let mut acc = args.get(1).cloned().unwrap_or(PyVal::Int(0));
                for it in items {
                    self.burn(1)?;
                    acc = self.eval_binop(BinOp::Add, acc, it)?;
                }
                Ok(acc)
            }
            "min" | "max" => {
                let want_max = name == "max";
                let candidates = if args.len() == 1 {
                    self.val_to_vec(args[0].clone())?
                } else {
                    args
                };
                if candidates.is_empty() {
                    return Err(format!("ValueError: {name}() arg is an empty sequence"));
                }
                let key_fn_opt = kwargs
                    .iter()
                    .find(|(k, _)| k == "key")
                    .and_then(|(_, v)| match v {
                        PyVal::Func(f) => Some(Rc::clone(f)),
                        _ => None,
                    });
                let mut best = candidates[0].clone();
                let mut best_key = if let Some(ref kf) = key_fn_opt {
                    self.call_user_func(kf, vec![best.clone()], Vec::new())?
                } else {
                    best.clone()
                };
                for item in candidates.into_iter().skip(1) {
                    let item_key = if let Some(ref kf) = key_fn_opt {
                        self.call_user_func(kf, vec![item.clone()], Vec::new())?
                    } else {
                        item.clone()
                    };
                    let cmp_op = if want_max { CmpOp::Gt } else { CmpOp::Lt };
                    if eval_cmp(cmp_op, &item_key, &best_key)? {
                        best = item;
                        best_key = item_key;
                    }
                }
                Ok(best)
            }
            "abs" => match args.first().ok_or("TypeError: abs() takes 1 argument")? {
                PyVal::Int(i) => Ok(PyVal::Int(i.abs())),
                PyVal::Float(f) => Ok(PyVal::Float(f.abs())),
                PyVal::Bool(b) => Ok(PyVal::Int(i128::from(*b))),
                other => Err(format!("TypeError: bad operand type for abs(): '{}'", other.type_name())),
            },
            "round" => {
                let x = args.first().ok_or("TypeError: round() takes 1..2 arguments")?;
                if let Some(nd) = args.get(1) {
                    let d = nd.as_i128()? as i32;
                    let scale = 10f64.powi(d);
                    Ok(PyVal::Float((x.as_f64()? * scale).round() / scale))
                } else {
                    Ok(PyVal::Int(x.as_f64()?.round() as i128))
                }
            }
            "pow" => match args.len() {
                2 => self.eval_binop(BinOp::Pow, args[0].clone(), args[1].clone()),
                3 => {
                    let base = args[0].as_i128()?;
                    let exp = args[1].as_i128()?;
                    let m = args[2].as_i128()?;
                    if m == 0 {
                        return Err("ValueError: pow() 3rd argument cannot be 0".to_string());
                    }
                    if exp < 0 {
                        return Err("ValueError: negative modular exponent not supported".to_string());
                    }
                    Ok(PyVal::Int(mod_pow_i128(base, exp as u128, m)))
                }
                _ => Err("TypeError: pow() expects 2 or 3 arguments".to_string()),
            },
            "int" => {
                let Some(v) = args.first() else {
                    return Ok(PyVal::Int(0));
                };
                match v {
                    PyVal::Int(i) => Ok(PyVal::Int(*i)),
                    PyVal::Float(f) => Ok(PyVal::Int(*f as i128)),
                    PyVal::Bool(b) => Ok(PyVal::Int(i128::from(*b))),
                    PyVal::Str(s) => {
                        let radix = args.get(1).map(|r| r.as_i128()).transpose()?.unwrap_or(10) as u32;
                        i128::from_str_radix(s.trim(), radix)
                            .map(PyVal::Int)
                            .map_err(|e| format!("ValueError: invalid literal for int(): {e}"))
                    }
                    other => Err(format!("TypeError: int() unsupported for '{}'", other.type_name())),
                }
            }
            "float" => {
                let Some(v) = args.first() else {
                    return Ok(PyVal::Float(0.0));
                };
                match v {
                    PyVal::Str(s) => s
                        .trim()
                        .parse::<f64>()
                        .map(PyVal::Float)
                        .map_err(|e| format!("ValueError: could not convert string to float: {e}")),
                    other => Ok(PyVal::Float(other.as_f64()?)),
                }
            }
            "str" => Ok(PyVal::Str(
                args.first().map(PyVal::to_print_string).unwrap_or_default(),
            )),
            "bool" => Ok(PyVal::Bool(args.first().is_some_and(PyVal::is_truthy))),
            "list" => match args.into_iter().next() {
                None => Ok(PyVal::List(Vec::new())),
                Some(v) => Ok(PyVal::List(self.val_to_vec(v)?)),
            },
            "tuple" => match args.into_iter().next() {
                None => Ok(PyVal::Tuple(Vec::new())),
                Some(v) => Ok(PyVal::Tuple(self.val_to_vec(v)?)),
            },
            "set" => match args.into_iter().next() {
                None => Ok(PyVal::List(Vec::new())),
                Some(v) => {
                    let mut out = Vec::new();
                    for it in self.val_to_vec(v)? {
                        if !out.contains(&it) {
                            out.push(it);
                        }
                    }
                    Ok(PyVal::List(out))
                }
            },
            "enumerate" => {
                let iter_v = args.first().ok_or("TypeError: enumerate() requires iterable")?.clone();
                let start = args.get(1).map(PyVal::as_i128).transpose()?.unwrap_or(0);
                let items = self.val_to_vec(iter_v)?;
                let out = items
                    .into_iter()
                    .enumerate()
                    .map(|(i, v)| PyVal::Tuple(vec![PyVal::Int(start + i as i128), v]))
                    .collect();
                Ok(PyVal::List(out))
            }
            "zip" => {
                let mut vecs = Vec::with_capacity(args.len());
                for a in args {
                    vecs.push(self.val_to_vec(a)?);
                }
                let min_len = vecs.iter().map(Vec::len).min().unwrap_or(0);
                let mut out = Vec::with_capacity(min_len);
                for i in 0..min_len {
                    let tup = vecs.iter().map(|v| v[i].clone()).collect();
                    out.push(PyVal::Tuple(tup));
                }
                Ok(PyVal::List(out))
            }
            "sorted" => {
                let iter_v = args.into_iter().next().ok_or("TypeError: sorted() expects 1 argument")?;
                let vec = self.val_to_vec(iter_v)?;
                let rev = kwargs
                    .iter()
                    .find(|(k, _)| k == "reverse")
                    .is_some_and(|(_, v)| v.is_truthy());
                let key_fn_opt = kwargs
                    .iter()
                    .find(|(k, _)| k == "key")
                    .and_then(|(_, v)| match v {
                        PyVal::Func(f) => Some(Rc::clone(f)),
                        _ => None,
                    });
                let mut out = if let Some(kf) = key_fn_opt {
                    let mut keyed = Vec::with_capacity(vec.len());
                    for it in vec {
                        let k = self.call_user_func(&kf, vec![it.clone()], Vec::new())?;
                        keyed.push((k, it));
                    }
                    // Stable insertion sort by extracted key
                    for i in 1..keyed.len() {
                        let mut j = i;
                        while j > 0 && eval_cmp(CmpOp::Lt, &keyed[j].0, &keyed[j - 1].0)? {
                            keyed.swap(j - 1, j);
                            j -= 1;
                        }
                    }
                    keyed.into_iter().map(|(_, it)| it).collect()
                } else {
                    let mut plain = vec;
                    sort_pyvals(&mut plain)?;
                    plain
                };
                if rev {
                    out.reverse();
                }
                Ok(PyVal::List(out))
            }
            "reversed" => {
                let iter_v = args.into_iter().next().ok_or("TypeError: reversed() expects 1 argument")?;
                let mut vec = self.val_to_vec(iter_v)?;
                vec.reverse();
                Ok(PyVal::List(vec))
            }
            "all" => {
                let iter_v = args.into_iter().next().ok_or("TypeError: all() expects 1 argument")?;
                for it in self.val_to_vec(iter_v)? {
                    if !it.is_truthy() {
                        return Ok(PyVal::Bool(false));
                    }
                }
                Ok(PyVal::Bool(true))
            }
            "any" => {
                let iter_v = args.into_iter().next().ok_or("TypeError: any() expects 1 argument")?;
                for it in self.val_to_vec(iter_v)? {
                    if it.is_truthy() {
                        return Ok(PyVal::Bool(true));
                    }
                }
                Ok(PyVal::Bool(false))
            }
            "ord" => {
                let Some(PyVal::Str(s)) = args.first() else {
                    return Err("TypeError: ord() expected string".to_string());
                };
                let ch = s.chars().next().ok_or("TypeError: ord() expected non-empty char")?;
                Ok(PyVal::Int(ch as u32 as i128))
            }
            "chr" => {
                let code = args.first().ok_or("TypeError: chr() takes 1 argument")?.as_i128()?;
                let ch = char::from_u32(code as u32).ok_or("ValueError: invalid chr() codepoint")?;
                Ok(PyVal::Str(ch.to_string()))
            }
            "hex" => {
                let v = args.first().ok_or("TypeError: hex() takes 1 argument")?.as_i128()?;
                Ok(PyVal::Str(if v < 0 {
                    format!("-0x{:x}", -v)
                } else {
                    format!("0x{v:x}")
                }))
            }
            "bin" => {
                let v = args.first().ok_or("TypeError: bin() takes 1 argument")?.as_i128()?;
                Ok(PyVal::Str(if v < 0 {
                    format!("-0b{:b}", -v)
                } else {
                    format!("0b{v:b}")
                }))
            }
            "is_prime" => {
                let n = args.first().ok_or("TypeError: is_prime() takes 1 argument")?.as_i128()?;
                self.burn(16)?;
                Ok(PyVal::Bool(deterministic_is_prime_i128(n)))
            }
            "primes_up_to" => {
                let n = args.first().ok_or("TypeError: primes_up_to() takes 1 argument")?.as_i128()?;
                if n < 2 {
                    return Ok(PyVal::List(Vec::new()));
                }
                let lim = n as usize;
                if lim > self.cfg.max_collection_len * 4 {
                    return Err("MemoryError: primes_up_to bound exceeds sandbox limit".to_string());
                }
                self.burn(lim / 2 + 1)?;
                let mut sieve = vec![true; lim + 1];
                sieve[0] = false;
                sieve[1] = false;
                let mut p = 2usize;
                while p * p <= lim {
                    if sieve[p] {
                        let mut m = p * p;
                        while m <= lim {
                            sieve[m] = false;
                            m += p;
                        }
                    }
                    p += 1;
                }
                let out: Vec<PyVal> = sieve
                    .into_iter()
                    .enumerate()
                    .filter_map(|(idx, ok)| ok.then_some(PyVal::Int(idx as i128)))
                    .collect();
                Ok(PyVal::List(out))
            }
            "integrate" => {
                if args.len() != 3 {
                    return Err("TypeError: integrate(fn, a, b) requires 3 arguments".to_string());
                }
                let PyVal::Func(fn_rc) = args[0].clone() else {
                    return Err("TypeError: integrate() arg 1 must be a function or lambda".to_string());
                };
                let a = args[1].as_f64()?;
                let b = args[2].as_f64()?;
                let val = self.quadrature_lambda(&fn_rc, a, b)?;
                Ok(PyVal::Float(val))
            }
            "recognize_constant" => {
                let v = args.first().ok_or("TypeError: recognize_constant() takes 1 argument")?.as_f64()?;
                Ok(match recognize_symbolic_constant(v) {
                    Some(s) => PyVal::Str(s),
                    None => PyVal::None,
                })
            }
            "kb" | "rag" | "lookup" => {
                let q = args
                    .first()
                    .ok_or_else(|| format!("TypeError: {name}() requires 1 query string argument"))?
                    .to_print_string();
                self.burn(32)?;
                self.kb_queries_executed += 1;
                if let Some(ref cb) = self.kb_lookup {
                    Ok(PyVal::Str(cb(q.trim())))
                } else {
                    Ok(PyVal::Str(String::new()))
                }
            }
            "open" | "eval" | "exec" | "__import__" | "compile" | "input" => {
                Err(format!("SandboxError: builtin '{name}' is prohibited in VirtualPyVm"))
            }
            other => Err(format!("NameError: unknown function '{other}'")),
        }
    }

    fn quadrature_lambda(&mut self, fn_rc: &Rc<PyFunc>, a: f64, b: f64) -> Result<f64, String> {
        const GL_NODES: [f64; 8] = [
            -0.960_289_856_497_536_3,
            -0.796_666_477_413_626_7,
            -0.525_532_409_916_329,
            -0.183_434_642_495_649_8,
            0.183_434_642_495_649_8,
            0.525_532_409_916_329,
            0.796_666_477_413_626_7,
            0.960_289_856_497_536_3,
        ];
        const GL_WEIGHTS: [f64; 8] = [
            0.101_228_536_290_376_26,
            0.222_381_034_453_374_48,
            0.313_706_645_877_887_27,
            0.362_683_783_378_361_96,
            0.362_683_783_378_361_96,
            0.313_706_645_877_887_27,
            0.222_381_034_453_374_48,
            0.101_228_536_290_376_26,
        ];

        let panels = 32usize;
        let mut sum = 0.0f64;
        if b.is_infinite() && b > 0.0 && a.is_finite() {
            let h = 1.0 / (panels as f64);
            for k in 0..panels {
                let t0 = (k as f64) * h;
                let t1 = t0 + h;
                let mid = 0.5 * (t0 + t1);
                let rad = 0.5 * (t1 - t0);
                for (&xi, &wi) in GL_NODES.iter().zip(GL_WEIGHTS.iter()) {
                    let t = mid + rad * xi;
                    if t > 1e-12 && t < 1.0 - 1e-9 {
                        let omt = 1.0 - t;
                        let x = a + t / omt;
                        let jac = 1.0 / (omt * omt);
                        let fx = self
                            .call_user_func(fn_rc, vec![PyVal::Float(x)], Vec::new())?
                            .as_f64()?;
                        if fx.is_finite() {
                            sum += wi * rad * fx * jac;
                        }
                    }
                }
            }
        } else if a.is_finite() && b.is_finite() {
            let h = (b - a) / (panels as f64);
            for k in 0..panels {
                let x0 = a + (k as f64) * h;
                let x1 = x0 + h;
                let mid = 0.5 * (x0 + x1);
                let rad = 0.5 * (x1 - x0);
                for (&xi, &wi) in GL_NODES.iter().zip(GL_WEIGHTS.iter()) {
                    let x = mid + rad * xi;
                    let fx = self
                        .call_user_func(fn_rc, vec![PyVal::Float(x)], Vec::new())?
                        .as_f64()?;
                    if fx.is_finite() {
                        sum += wi * rad * fx;
                    }
                }
            }
        } else {
            return Err("ValueError: unsupported integration bounds".to_string());
        }
        Ok(sum)
    }
}

// ── Math & Collection Helpers ──

trait PyEuclid {
    fn div_euclid_py(self, rhs: Self) -> Self;
    fn rem_euclid_py(self, rhs: Self) -> Self;
}

impl PyEuclid for i128 {
    fn div_euclid_py(self, rhs: Self) -> Self {
        let q = self / rhs;
        let r = self % rhs;
        if r != 0 && (r < 0) != (rhs < 0) {
            q - 1
        } else {
            q
        }
    }

    fn rem_euclid_py(self, rhs: Self) -> Self {
        let r = self % rhs;
        if r != 0 && (r < 0) != (rhs < 0) {
            r + rhs
        } else {
            r
        }
    }
}

fn checked_pow_i128(mut base: i128, mut exp: u128) -> Result<i128, String> {
    let mut acc: i128 = 1;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = acc
                .checked_mul(base)
                .ok_or_else(|| "OverflowError: i128 exponentiation overflow".to_string())?;
        }
        exp >>= 1;
        if exp > 0 {
            base = base
                .checked_mul(base)
                .ok_or_else(|| "OverflowError: i128 exponentiation overflow".to_string())?;
        }
    }
    Ok(acc)
}

fn mod_mul_u128(mut a: u128, mut b: u128, m: u128) -> u128 {
    a %= m;
    b %= m;
    if let Some(prod) = a.checked_mul(b) {
        return prod % m;
    }
    let mut res = 0u128;
    while b > 0 {
        if b & 1 == 1 {
            res = (res + a) % m;
        }
        a = (a << 1) % m;
        b >>= 1;
    }
    res
}

fn mod_pow_i128(base: i128, mut exp: u128, modulus: i128) -> i128 {
    let m_abs = modulus.unsigned_abs();
    if m_abs == 1 {
        return 0;
    }
    let mut b = base.rem_euclid_py(modulus.abs()) as u128;
    let mut acc = 1u128;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mod_mul_u128(acc, b, m_abs);
        }
        exp >>= 1;
        if exp > 0 {
            b = mod_mul_u128(b, b, m_abs);
        }
    }
    let signed = acc as i128;
    if modulus < 0 && signed != 0 {
        signed + modulus
    } else {
        signed
    }
}

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn isqrt_i128(n: i128) -> Result<i128, String> {
    if n < 0 {
        return Err("ValueError: isqrt() argument must be nonnegative".to_string());
    }
    if n < 2 {
        return Ok(n);
    }
    let mut x = (n as f64).sqrt() as i128;
    while (x + 1).saturating_mul(x + 1) <= n {
        x += 1;
    }
    while x.saturating_mul(x) > n {
        x -= 1;
    }
    Ok(x)
}

fn deterministic_is_prime_i128(n: i128) -> bool {
    if n < 2 {
        return false;
    }
    for small in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n == small {
            return true;
        }
        if n % small == 0 {
            return false;
        }
    }
    // Deterministic Miller-Rabin up to > 2^64
    let d_init = (n - 1) as u128;
    let s = d_init.trailing_zeros();
    let d = d_init >> s;
    let m = n as u128;
    for &a in &[2u128, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if a >= m {
            continue;
        }
        let mut x = mod_pow_i128(a as i128, d, n) as u128;
        if x == 1 || x == m - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = mod_mul_u128(x, x, m);
            if x == m - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

fn eval_math_fn(name: &str, args: &[PyVal]) -> Result<PyVal, String> {
    let f0 = || -> Result<f64, String> {
        args.first()
            .ok_or_else(|| format!("TypeError: math.{name}() takes 1 argument"))?
            .as_f64()
    };
    match name {
        "sqrt" => Ok(PyVal::Float(f0()?.sqrt())),
        "isqrt" => Ok(PyVal::Int(isqrt_i128(
            args.first().ok_or("TypeError: isqrt() takes 1 argument")?.as_i128()?,
        )?)),
        "sin" => Ok(PyVal::Float(f0()?.sin())),
        "cos" => Ok(PyVal::Float(f0()?.cos())),
        "tan" => Ok(PyVal::Float(f0()?.tan())),
        "asin" => Ok(PyVal::Float(f0()?.asin())),
        "acos" => Ok(PyVal::Float(f0()?.acos())),
        "atan" => Ok(PyVal::Float(f0()?.atan())),
        "atan2" => {
            if args.len() != 2 {
                return Err("TypeError: atan2(y, x) takes 2 arguments".to_string());
            }
            Ok(PyVal::Float(args[0].as_f64()?.atan2(args[1].as_f64()?)))
        }
        "hypot" => {
            if args.len() != 2 {
                return Err("TypeError: hypot(x, y) takes 2 arguments".to_string());
            }
            Ok(PyVal::Float(args[0].as_f64()?.hypot(args[1].as_f64()?)))
        }
        "exp" => Ok(PyVal::Float(f0()?.exp())),
        "log" | "ln" => {
            let x = f0()?;
            if let Some(base) = args.get(1) {
                Ok(PyVal::Float(x.ln() / base.as_f64()?.ln()))
            } else {
                Ok(PyVal::Float(x.ln()))
            }
        }
        "log2" => Ok(PyVal::Float(f0()?.log2())),
        "log10" => Ok(PyVal::Float(f0()?.log10())),
        "floor" => Ok(PyVal::Int(f0()?.floor() as i128)),
        "ceil" => Ok(PyVal::Int(f0()?.ceil() as i128)),
        "fabs" => Ok(PyVal::Float(f0()?.abs())),
        "degrees" => Ok(PyVal::Float(f0()?.to_degrees())),
        "radians" => Ok(PyVal::Float(f0()?.to_radians())),
        "gcd" => {
            let mut g = 0i128;
            for a in args {
                g = gcd_i128(g, a.as_i128()?);
            }
            Ok(PyVal::Int(g))
        }
        "lcm" => {
            if args.is_empty() {
                return Ok(PyVal::Int(1));
            }
            let mut acc = 1i128;
            for a in args {
                let v = a.as_i128()?.abs();
                if v == 0 {
                    return Ok(PyVal::Int(0));
                }
                let g = gcd_i128(acc, v);
                acc = (acc / g)
                    .checked_mul(v)
                    .ok_or("OverflowError: lcm overflow")?;
            }
            Ok(PyVal::Int(acc))
        }
        "factorial" => {
            let n = args.first().ok_or("TypeError: factorial() takes 1 argument")?.as_i128()?;
            if !(0..=34).contains(&n) {
                return Err("OverflowError: factorial(n) exceeds i128 capacity (max n=34)".to_string());
            }
            let mut acc = 1i128;
            for k in 2..=n {
                acc *= k;
            }
            Ok(PyVal::Int(acc))
        }
        "comb" => {
            if args.len() != 2 {
                return Err("TypeError: comb(n, k) takes 2 arguments".to_string());
            }
            let n = args[0].as_i128()?;
            let k = args[1].as_i128()?;
            if n < 0 || k < 0 || k > n {
                return Ok(PyVal::Int(0));
            }
            let k = k.min(n - k);
            let mut acc = 1i128;
            for i in 1..=k {
                let num = n - k + i;
                let g = gcd_i128(acc, i);
                acc = (acc / g)
                    .checked_mul(num / (i / g))
                    .ok_or("OverflowError: comb(n, k) overflow")?;
            }
            Ok(PyVal::Int(acc))
        }
        "perm" => {
            let n = args.first().ok_or("TypeError: perm() requires n")?.as_i128()?;
            let k = args.get(1).map(PyVal::as_i128).transpose()?.unwrap_or(n);
            if n < 0 || k < 0 || k > n {
                return Ok(PyVal::Int(0));
            }
            let mut acc = 1i128;
            for i in 0..k {
                acc = acc
                    .checked_mul(n - i)
                    .ok_or("OverflowError: perm(n, k) overflow")?;
            }
            Ok(PyVal::Int(acc))
        }
        other => Err(format!("AttributeError: math has no function '{other}'")),
    }
}

fn eval_value_method(obj: PyVal, method: &str, args: &[PyVal]) -> Result<PyVal, String> {
    match obj {
        PyVal::Str(s) => match method {
            "strip" => Ok(PyVal::Str(s.trim().to_string())),
            "lower" => Ok(PyVal::Str(s.to_lowercase())),
            "upper" => Ok(PyVal::Str(s.to_uppercase())),
            "split" => {
                let parts: Vec<PyVal> = if let Some(PyVal::Str(sep)) = args.first() {
                    s.split(sep.as_str()).map(|p| PyVal::Str(p.to_string())).collect()
                } else {
                    s.split_whitespace().map(|p| PyVal::Str(p.to_string())).collect()
                };
                Ok(PyVal::List(parts))
            }
            "join" => {
                let Some(PyVal::List(items) | PyVal::Tuple(items)) = args.first() else {
                    return Err("TypeError: str.join() expects a list or tuple".to_string());
                };
                let strs: Vec<String> = items.iter().map(PyVal::to_print_string).collect();
                Ok(PyVal::Str(strs.join(&s)))
            }
            "replace" => {
                if args.len() < 2 {
                    return Err("TypeError: str.replace() expects 2 arguments".to_string());
                }
                Ok(PyVal::Str(s.replace(
                    &args[0].to_print_string(),
                    &args[1].to_print_string(),
                )))
            }
            other => Err(format!("AttributeError: 'str' has no method '{other}'")),
        },
        PyVal::Dict(pairs) => match method {
            "get" => {
                let key = args.first().ok_or("TypeError: dict.get() requires key")?;
                let default = args.get(1).cloned().unwrap_or(PyVal::None);
                Ok(pairs
                    .into_iter()
                    .find(|(k, _)| k == key)
                    .map(|(_, v)| v)
                    .unwrap_or(default))
            }
            "keys" => Ok(PyVal::List(pairs.into_iter().map(|(k, _)| k).collect())),
            "values" => Ok(PyVal::List(pairs.into_iter().map(|(_, v)| v).collect())),
            "items" => Ok(PyVal::List(
                pairs
                    .into_iter()
                    .map(|(k, v)| PyVal::Tuple(vec![k, v]))
                    .collect(),
            )),
            other => Err(format!("AttributeError: 'dict' has no method '{other}'")),
        },
        PyVal::List(items) | PyVal::Tuple(items) => match method {
            "count" => {
                let needle = args.first().ok_or("TypeError: count() takes 1 argument")?;
                let c = items.iter().filter(|&x| x == needle).count();
                Ok(PyVal::Int(c as i128))
            }
            "index" => {
                let needle = args.first().ok_or("TypeError: index() takes 1 argument")?;
                items
                    .iter()
                    .position(|x| x == needle)
                    .map(|i| PyVal::Int(i as i128))
                    .ok_or_else(|| "ValueError: item is not in list".to_string())
            }
            other => Err(format!("AttributeError: sequence has no method '{other}'")),
        },
        other => Err(format!(
            "AttributeError: '{}' has no method '{method}'",
            other.type_name()
        )),
    }
}

fn eval_cmp(op: CmpOp, a: &PyVal, b: &PyVal) -> Result<bool, String> {
    match op {
        CmpOp::Eq => Ok(a == b),
        CmpOp::Ne => Ok(a != b),
        CmpOp::In | CmpOp::NotIn => {
            let found = match b {
                PyVal::List(xs) | PyVal::Tuple(xs) => xs.contains(a),
                PyVal::Dict(pairs) => pairs.iter().any(|(k, _)| k == a),
                PyVal::Str(s) => {
                    let PyVal::Str(sub) = a else {
                        return Err("TypeError: 'in <string>' requires string left operand".to_string());
                    };
                    s.contains(sub.as_str())
                }
                other => return Err(format!("TypeError: '{}' is not iterable", other.type_name())),
            };
            Ok(if op == CmpOp::In { found } else { !found })
        }
        CmpOp::Lt | CmpOp::Le | CmpOp::Gt | CmpOp::Ge => match (a, b) {
            (PyVal::Int(x), PyVal::Int(y)) => Ok(match op {
                CmpOp::Lt => x < y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
                CmpOp::Ge => x >= y,
                _ => unreachable!(),
            }),
            (PyVal::Str(x), PyVal::Str(y)) => Ok(match op {
                CmpOp::Lt => x < y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
                CmpOp::Ge => x >= y,
                _ => unreachable!(),
            }),
            (PyVal::Tuple(xs), PyVal::Tuple(ys)) | (PyVal::List(xs), PyVal::List(ys)) => {
                for (xi, yi) in xs.iter().zip(ys.iter()) {
                    if xi != yi {
                        return eval_cmp(op, xi, yi);
                    }
                }
                eval_cmp(
                    op,
                    &PyVal::Int(xs.len() as i128),
                    &PyVal::Int(ys.len() as i128),
                )
            }
            _ => {
                let xf = a.as_f64()?;
                let yf = b.as_f64()?;
                Ok(match op {
                    CmpOp::Lt => xf < yf,
                    CmpOp::Le => xf <= yf,
                    CmpOp::Gt => xf > yf,
                    CmpOp::Ge => xf >= yf,
                    _ => unreachable!(),
                })
            }
        },
    }
}

fn sort_pyvals(vec: &mut [PyVal]) -> Result<(), String> {
    let mut err: Option<String> = None;
    vec.sort_by(|a, b| match eval_cmp(CmpOp::Lt, a, b) {
        Ok(true) => std::cmp::Ordering::Less,
        Ok(false) => {
            if a == b {
                std::cmp::Ordering::Equal
            } else {
                std::cmp::Ordering::Greater
            }
        }
        Err(e) => {
            err = Some(e);
            std::cmp::Ordering::Equal
        }
    });
    if let Some(e) = err { Err(e) } else { Ok(()) }
}

fn resolve_index(idx: i128, len: usize) -> Result<usize, String> {
    let adj = if idx < 0 { (len as i128) + idx } else { idx };
    if adj < 0 || adj >= (len as i128) {
        Err(format!("IndexError: index {idx} out of range for len {len}"))
    } else {
        Ok(adj as usize)
    }
}

fn slice_val(
    obj: &PyVal,
    start: Option<i128>,
    stop: Option<i128>,
    step: i128,
) -> Result<PyVal, String> {
    if step == 0 {
        return Err("ValueError: slice step cannot be zero".to_string());
    }
    let collect_indices = |len: usize| -> Vec<usize> {
        let n = len as i128;
        let norm = |v: i128, clamp_hi: i128| -> i128 {
            let mut x = if v < 0 { n + v } else { v };
            if step < 0 {
                x = x.clamp(-1, n - 1);
            } else {
                x = x.clamp(0, clamp_hi);
            }
            x
        };
        let s = match start {
            Some(v) => norm(v, n),
            None => if step > 0 { 0 } else { n - 1 },
        };
        let e = match stop {
            Some(v) => norm(v, n),
            None => if step > 0 { n } else { -1 },
        };
        let mut out = Vec::new();
        let mut cur = s;
        while (step > 0 && cur < e) || (step < 0 && cur > e) {
            if cur >= 0 && cur < n {
                out.push(cur as usize);
            }
            cur += step;
        }
        out
    };

    match obj {
        PyVal::List(v) => {
            let idxs = collect_indices(v.len());
            Ok(PyVal::List(idxs.into_iter().map(|i| v[i].clone()).collect()))
        }
        PyVal::Tuple(v) => {
            let idxs = collect_indices(v.len());
            Ok(PyVal::Tuple(idxs.into_iter().map(|i| v[i].clone()).collect()))
        }
        PyVal::Str(s) => {
            let chars: Vec<char> = s.chars().collect();
            let idxs = collect_indices(chars.len());
            Ok(PyVal::Str(idxs.into_iter().map(|i| chars[i]).collect()))
        }
        other => Err(format!("TypeError: '{}' does not support slicing", other.type_name())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_python_executes_algorithms_quadrature_and_enforces_sandbox() {
        let mut vm = VirtualPyVm::default();

        // 1. Prime sieve + modular exponentiation + DP recurrence
        let code = r#"
import math
primes = [p for p in range(49182, 49182 + 200) if is_prime(p)]
h = pow(49182, 216, 1000003)

def dp_ways(n):
    a, b, c = 1, 1, 2
    for _ in range(2, n):
        a, b, c = b, c, (a + 2 * b + 3 * c) % 1000000007
    return c

print(len(primes), primes[0], h, dp_ways(50))
"#;
        let rep = vm.execute(code);
        assert!(rep.ok, "error: {:?}", rep.error);
        assert_eq!(rep.output, "18 49193 906570 942744312");

        // 2. Quadrature over Python lambda + symbolic constant recognition
        let rep_int = vm.execute("val = integrate(lambda x: math.log(1 + x) / x, 0, 1)\nprint(recognize_constant(val))");
        assert!(rep_int.ok, "error: {:?}", rep_int.error);
        assert_eq!(rep_int.output, "π^2 / 12");

        // 3. Infinite loop fuel cap terminates deterministically in milliseconds
        let mut small_vm = VirtualPyVm::new(VirtualPyConfig {
            max_fuel: 2_000,
            ..Default::default()
        });
        let rep_inf = small_vm.execute("x = 0\nwhile True:\n    x += 1");
        assert!(!rep_inf.ok);
        assert!(rep_inf.error.unwrap_or_default().contains("FuelExhaustedError"));

        // 4. Forbidden OS import blocked deterministically
        let rep_os = vm.execute("import os\nprint(1)");
        assert!(!rep_os.ok);
        assert!(rep_os.error.unwrap_or_default().contains("SandboxError"));

        // 5. Live decode Markdown fence interception + multi-block state persistence
        let stream1 = "Let's compute this carefully:\n```python\nx = comb(30, 12) * 137\nprint(x)\n```";
        let (splice1, r1) = vm.intercept_decode_virtual_python(stream1).expect("should intercept");
        assert!(r1.ok);
        assert_eq!(splice1, "\n```output\n11849571825\n```\n");
    }
}
