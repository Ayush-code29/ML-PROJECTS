"""Modern Calculator Application in a single Python file using Tkinter.

Features:
- Standard & Scientific modes (toggleable)
- Light & Dark themes (toggleable)
- Safe AST-based math expression evaluator (no raw eval)
- Floating-point precision cleanup (e.g., 0.1 + 0.2 -> 0.3)
- Memory operations (MC, MR, M+, M-, MS)
- Interactive calculation history panel
- Full keyboard shortcuts and clipboard copy
"""

from __future__ import annotations

import ast
import ctypes
import math
import operator
import tkinter as tk
from dataclasses import dataclass
from typing import Callable


class CalculationError(Exception):
    """Raised when an expression cannot be evaluated cleanly."""


@dataclass(frozen=True)
class HistoryItem:
    """Single entry in the calculation history."""

    expression: str
    result: str


class CalculatorEngine:
    """Safe mathematical expression evaluator and state manager."""

    _BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    _UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def __init__(self) -> None:
        self.angle_unit: str = "DEG"  # "DEG" or "RAD"
        self.memory: float = 0.0
        self.has_memory: bool = False
        self.history: list[HistoryItem] = []

    def _trig_input(self, value: float) -> float:
        return math.radians(value) if self.angle_unit == "DEG" else value

    def _trig_output(self, value: float) -> float:
        return math.degrees(value) if self.angle_unit == "DEG" else value

    def _functions(self) -> dict[str, Callable[..., float]]:
        return {
            "sin": lambda x: math.sin(self._trig_input(x)),
            "cos": lambda x: math.cos(self._trig_input(x)),
            "tan": lambda x: self._safe_tan(x),
            "asin": lambda x: self._trig_output(math.asin(x)),
            "acos": lambda x: self._trig_output(math.acos(x)),
            "atan": lambda x: self._trig_output(math.atan(x)),
            "sqrt": math.sqrt,
            "cbrt": lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x),
            "log": math.log10,
            "ln": math.log,
            "exp": math.exp,
            "abs": abs,
            "fact": self._safe_factorial,
        }

    def _safe_tan(self, x: float) -> float:
        rad = self._trig_input(x)
        if abs(math.cos(rad)) < 1e-12:
            raise CalculationError("Undefined (tan)")
        return math.tan(rad)

    @staticmethod
    def _safe_factorial(x: float) -> float:
        if x < 0 or not float(x).is_integer():
            raise CalculationError("Factorial requires non-negative integer")
        n = int(x)
        if n > 170:
            raise CalculationError("Overflow")
        return float(math.factorial(n))

    _CONSTANTS: dict[str, float] = {
        "pi": math.pi,
        "e": math.e,
    }

    @staticmethod
    def normalize_expression(expr: str) -> str:
        """Convert UI symbols into Python-parseable math syntax."""
        replacements = (
            ("×", "*"),
            ("÷", "/"),
            ("−", "-"),
            ("^", "**"),
            ("π", "pi"),
            ("√(", "sqrt("),
        )
        normalized = expr.strip()
        for old, new in replacements:
            normalized = normalized.replace(old, new)
        return normalized

    @staticmethod
    def format_number(value: float) -> str:
        """Format floats cleanly, removing spurious binary rounding artifacts."""
        if math.isnan(value):
            raise CalculationError("Not a number")
        if math.isinf(value):
            raise CalculationError("Overflow")

        # Snap tiny floating-point noise (e.g. sin(pi), 0.1 + 0.2)
        if abs(value) < 1e-14:
            return "0"

        abs_val = abs(value)
        if abs_val >= 1e12 or (0 < abs_val < 1e-9):
            formatted = f"{value:.10g}"
            return formatted.replace("e+0", "e+").replace("e-0", "e-")

        rounded = round(value, 12)
        if rounded == int(rounded):
            return str(int(rounded))

        text = f"{rounded:.12f}".rstrip("0").rstrip(".")
        return "0" if text == "-0" else text

    def evaluate(self, expression: str, record_history: bool = True) -> str:
        """Safely evaluate a mathematical expression and return formatted output."""
        cleaned = self.normalize_expression(expression)
        if not cleaned:
            return "0"

        # Auto-close unmatched opening parentheses for convenience
        open_parens = cleaned.count("(") - cleaned.count(")")
        if open_parens > 0:
            cleaned += ")" * open_parens

        try:
            tree = ast.parse(cleaned, mode="eval")
            result = self._eval_node(tree.body)
            formatted = self.format_number(float(result))
        except ZeroDivisionError as exc:
            raise CalculationError("Cannot divide by zero") from exc
        except OverflowError as exc:
            raise CalculationError("Overflow") from exc
        except ValueError as exc:
            raise CalculationError("Domain error") from exc
        except SyntaxError as exc:
            raise CalculationError("Syntax error") from exc

        if record_history:
            self.history.insert(0, HistoryItem(expression=expression, result=formatted))
            if len(self.history) > 50:
                self.history.pop()
        return formatted

    def _eval_node(self, node: ast.AST) -> float:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            raise CalculationError("Invalid constant")

        if isinstance(node, ast.Name):
            if node.id in self._CONSTANTS:
                return self._CONSTANTS[node.id]
            raise CalculationError(f"Unknown symbol: {node.id}")

        if isinstance(node, ast.BinOp):
            op_fn = self._BINARY_OPS.get(type(node.op))
            if op_fn is None:
                raise CalculationError("Unsupported operator")
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000 and abs(left) > 1:
                raise CalculationError("Overflow")
            return float(op_fn(left, right))

        if isinstance(node, ast.UnaryOp):
            op_fn = self._UNARY_OPS.get(type(node.op))
            if op_fn is None:
                raise CalculationError("Unsupported unary operator")
            return float(op_fn(self._eval_node(node.operand)))

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise CalculationError("Invalid function call")
            funcs = self._functions()
            fn = funcs.get(node.func.id)
            if fn is None or len(node.args) != 1:
                raise CalculationError("Unsupported function")
            arg = self._eval_node(node.args[0])
            return float(fn(arg))

        raise CalculationError("Invalid expression")

    def memory_clear(self) -> None:
        self.memory = 0.0
        self.has_memory = False

    def memory_recall(self) -> str:
        return self.format_number(self.memory)

    def memory_store(self, value_text: str) -> None:
        val = float(self.evaluate(value_text, record_history=False))
        self.memory = val
        self.has_memory = True

    def memory_add(self, value_text: str) -> None:
        val = float(self.evaluate(value_text, record_history=False))
        self.memory = self.memory + val if self.has_memory else val
        self.has_memory = True

    def memory_subtract(self, value_text: str) -> None:
        val = float(self.evaluate(value_text, record_history=False))
        self.memory = self.memory - val if self.has_memory else -val
        self.has_memory = True


THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#181A20",
        "surface": "#20232B",
        "display_bg": "#1D2027",
        "text_primary": "#F4F6FB",
        "text_secondary": "#9AA3B5",
        "text_muted": "#6B7487",
        "btn_num": "#2A2E39",
        "btn_num_hover": "#353A48",
        "btn_num_active": "#404657",
        "btn_fn": "#232630",
        "btn_fn_hover": "#2E3240",
        "btn_fn_active": "#393E4F",
        "btn_op": "#2C3347",
        "btn_op_hover": "#374059",
        "btn_op_active": "#434E6B",
        "op_fg": "#8BB4FF",
        "accent": "#4C8BF5",
        "accent_hover": "#5E98F8",
        "accent_active": "#3B77DC",
        "accent_fg": "#FFFFFF",
        "danger_fg": "#FF7A85",
        "border": "#2C303C",
        "mem_badge": "#313C52",
    },
    "light": {
        "bg": "#F2F4F8",
        "surface": "#FFFFFF",
        "display_bg": "#E9EDF5",
        "text_primary": "#161922",
        "text_secondary": "#5B6475",
        "text_muted": "#8891A3",
        "btn_num": "#FFFFFF",
        "btn_num_hover": "#F5F7FB",
        "btn_num_active": "#E6EAF2",
        "btn_fn": "#E5E9F2",
        "btn_fn_hover": "#D9DFEC",
        "btn_fn_active": "#CCD4E5",
        "btn_op": "#DCE6FA",
        "btn_op_hover": "#CCDCFA",
        "btn_op_active": "#BCD0F7",
        "op_fg": "#1D5AD6",
        "accent": "#2563EB",
        "accent_hover": "#1D4ED8",
        "accent_active": "#1E40AF",
        "accent_fg": "#FFFFFF",
        "danger_fg": "#DC2626",
        "border": "#D8DFEC",
        "mem_badge": "#DCE6FA",
    },
}


class HoverButton(tk.Button):
    """Flat button with smooth hover and active press states."""

    def __init__(self, master: tk.Misc, **kwargs: object) -> None:
        self._bg_normal = str(kwargs.get("bg", "#2A2E39"))
        self._bg_hover = str(kwargs.pop("hover_bg", self._bg_normal))
        self._bg_active = str(kwargs.pop("active_bg", self._bg_hover))
        super().__init__(
            master,
            relief=tk.FLAT,
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            activebackground=self._bg_active,
            **kwargs,
        )
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

    def set_palette(self, bg: str, hover_bg: str, active_bg: str, fg: str) -> None:
        self._bg_normal = bg
        self._bg_hover = hover_bg
        self._bg_active = active_bg
        self.configure(bg=bg, fg=fg, activebackground=active_bg, activeforeground=fg)

    def _on_enter(self, _event: tk.Event) -> None:
        if str(self["state"]) != "disabled":
            self.configure(bg=self._bg_hover)

    def _on_leave(self, _event: tk.Event) -> None:
        self.configure(bg=self._bg_normal)


class CalculatorApp:
    """Tkinter GUI controller for the calculator."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.engine = CalculatorEngine()
        self.theme_name = "dark"
        self.scientific_mode = False
        self.history_visible = False

        self.expression = ""
        self.display_text = "0"
        self.just_evaluated = False
        self.has_error = False

        self._button_roles: list[tuple[HoverButton, str]] = []
        self._scientific_buttons: list[HoverButton] = []
        self._mem_buttons: dict[str, HoverButton] = {}

        self._configure_window()
        self._build_ui()
        self._bind_keyboard()
        self._apply_theme()
        self._update_display()

    def _configure_window(self) -> None:
        self.root.title("Calculator")
        self.root.geometry("380x600")
        self.root.minsize(340, 520)

    def _build_ui(self) -> None:
        self.main_container = tk.Frame(self.root, padx=14, pady=12)
        self.main_container.pack(fill=tk.BOTH, expand=True)

        # Left column: Calculator core; Right column: optional History drawer
        self.calc_frame = tk.Frame(self.main_container)
        self.calc_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.history_frame = tk.Frame(self.main_container, width=230, padx=10)
        self._build_header()
        self._build_display()
        self._build_memory_bar()
        self._build_keypad()
        self._build_history_panel()

    def _build_header(self) -> None:
        self.header_frame = tk.Frame(self.calc_frame)
        self.header_frame.pack(fill=tk.X, pady=(0, 8))

        self.mode_btn = HoverButton(
            self.header_frame,
            text="Standard ▾",
            font=("Segoe UI Semibold", 10),
            padx=10,
            pady=4,
            command=self._toggle_mode,
        )
        self.mode_btn.pack(side=tk.LEFT)
        self._button_roles.append((self.mode_btn, "fn"))

        self.angle_btn = HoverButton(
            self.header_frame,
            text="DEG",
            font=("Segoe UI Semibold", 9),
            padx=8,
            pady=4,
            command=self._toggle_angle_unit,
        )
        self._button_roles.append((self.angle_btn, "fn"))

        self.history_btn = HoverButton(
            self.header_frame,
            text="History",
            font=("Segoe UI", 9),
            padx=10,
            pady=4,
            command=self._toggle_history,
        )
        self.history_btn.pack(side=tk.RIGHT, padx=(6, 0))
        self._button_roles.append((self.history_btn, "fn"))

        self.theme_btn = HoverButton(
            self.header_frame,
            text="☀ Light",
            font=("Segoe UI", 9),
            padx=10,
            pady=4,
            command=self._toggle_theme,
        )
        self.theme_btn.pack(side=tk.RIGHT)
        self._button_roles.append((self.theme_btn, "fn"))

    def _build_display(self) -> None:
        self.display_card = tk.Frame(self.calc_frame, padx=14, pady=12)
        self.display_card.pack(fill=tk.X, pady=(0, 8))

        top_meta = tk.Frame(self.display_card)
        top_meta.pack(fill=tk.X)
        self.top_meta_frame = top_meta

        self.mem_badge = tk.Label(
            top_meta,
            text="",
            font=("Segoe UI Semibold", 8),
            padx=6,
            pady=1,
        )
        self.mem_badge.pack(side=tk.LEFT)

        self.expr_label = tk.Label(
            top_meta,
            text="",
            font=("Segoe UI", 11),
            anchor="e",
        )
        self.expr_label.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        self.result_var = tk.StringVar(value="0")
        self.result_label = tk.Label(
            self.display_card,
            textvariable=self.result_var,
            font=("Segoe UI Semibold", 32),
            anchor="e",
            pady=4,
        )
        self.result_label.pack(fill=tk.X)
        self.result_label.bind("<Button-1>", lambda _e: self._copy_result())

        self.status_label = tk.Label(
            self.display_card,
            text="Click result to copy",
            font=("Segoe UI", 8),
            anchor="e",
        )
        self.status_label.pack(fill=tk.X)

    def _build_memory_bar(self) -> None:
        self.memory_frame = tk.Frame(self.calc_frame)
        self.memory_frame.pack(fill=tk.X, pady=(0, 8))

        mem_actions: list[tuple[str, Callable[[], None]]] = [
            ("MC", self._mem_clear),
            ("MR", self._mem_recall),
            ("M+", self._mem_add),
            ("M-", self._mem_subtract),
            ("MS", self._mem_store),
        ]
        for idx, (label, cmd) in enumerate(mem_actions):
            self.memory_frame.columnconfigure(idx, weight=1)
            btn = HoverButton(
                self.memory_frame,
                text=label,
                font=("Segoe UI Semibold", 9),
                pady=5,
                command=cmd,
            )
            btn.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 4, 0))
            self._button_roles.append((btn, "fn"))
            self._mem_buttons[label] = btn

    def _build_keypad(self) -> None:
        self.keypad_container = tk.Frame(self.calc_frame)
        self.keypad_container.pack(fill=tk.BOTH, expand=True)

        # Scientific strip (hidden in Standard mode)
        self.sci_frame = tk.Frame(self.keypad_container)
        sci_buttons: list[tuple[str, Callable[[], None]]] = [
            ("sin", lambda: self._append_function("sin(")),
            ("cos", lambda: self._append_function("cos(")),
            ("tan", lambda: self._append_function("tan(")),
            ("π", lambda: self._append_constant("π")),
            ("e", lambda: self._append_constant("e")),
            ("√x", lambda: self._append_function("√(")),
            ("x²", lambda: self._apply_unary_expression("square")),
            ("xʸ", lambda: self._append_operator("^")),
            ("log", lambda: self._append_function("log(")),
            ("ln", lambda: self._append_function("ln(")),
            ("(", lambda: self._append_paren("(")),
            (")", lambda: self._append_paren(")")),
            ("n!", lambda: self._apply_unary_expression("fact")),
            ("1/x", lambda: self._apply_unary_expression("inv")),
            ("|x|", lambda: self._apply_unary_expression("abs")),
        ]
        for i, (text, cmd) in enumerate(sci_buttons):
            r, c = divmod(i, 5)
            self.sci_frame.columnconfigure(c, weight=1, uniform="sci")
            self.sci_frame.rowconfigure(r, weight=1)
            btn = HoverButton(
                self.sci_frame,
                text=text,
                font=("Segoe UI", 10),
                pady=8,
                command=cmd,
            )
            btn.grid(row=r, column=c, sticky="nsew", padx=3, pady=3)
            self._button_roles.append((btn, "fn"))
            self._scientific_buttons.append(btn)

        # Standard keypad (6 rows x 4 columns)
        self.std_frame = tk.Frame(self.keypad_container)
        self.std_frame.pack(fill=tk.BOTH, expand=True)

        layout: list[list[tuple[str, str, Callable[[], None]]]] = [
            [
                ("%", "fn", self._apply_percent),
                ("CE", "fn", self._clear_entry),
                ("C", "danger", self._clear_all),
                ("⌫", "fn", self._backspace),
            ],
            [
                ("1/x", "fn", lambda: self._apply_unary_expression("inv")),
                ("x²", "fn", lambda: self._apply_unary_expression("square")),
                ("√x", "fn", lambda: self._apply_unary_expression("sqrt")),
                ("÷", "op", lambda: self._append_operator("÷")),
            ],
            [
                ("7", "num", lambda: self._append_digit("7")),
                ("8", "num", lambda: self._append_digit("8")),
                ("9", "num", lambda: self._append_digit("9")),
                ("×", "op", lambda: self._append_operator("×")),
            ],
            [
                ("4", "num", lambda: self._append_digit("4")),
                ("5", "num", lambda: self._append_digit("5")),
                ("6", "num", lambda: self._append_digit("6")),
                ("−", "op", lambda: self._append_operator("−")),
            ],
            [
                ("1", "num", lambda: self._append_digit("1")),
                ("2", "num", lambda: self._append_digit("2")),
                ("3", "num", lambda: self._append_digit("3")),
                ("+", "op", lambda: self._append_operator("+")),
            ],
            [
                ("±", "num", self._toggle_sign),
                ("0", "num", lambda: self._append_digit("0")),
                (".", "num", self._append_decimal),
                ("=", "accent", self._evaluate),
            ],
        ]

        for r, row in enumerate(layout):
            self.std_frame.rowconfigure(r, weight=1, uniform="std_row")
            for c, (label, role, cmd) in enumerate(row):
                self.std_frame.columnconfigure(c, weight=1, uniform="std_col")
                font_size = 15 if role in {"num", "op", "accent"} else 12
                font_weight = "Semibold" if role in {"num", "accent"} else ""
                btn = HoverButton(
                    self.std_frame,
                    text=label,
                    font=(f"Segoe UI {font_weight}".strip(), font_size),
                    command=cmd,
                )
                btn.grid(row=r, column=c, sticky="nsew", padx=3, pady=3)
                self._button_roles.append((btn, role))

    def _build_history_panel(self) -> None:
        hist_header = tk.Frame(self.history_frame)
        hist_header.pack(fill=tk.X, pady=(0, 8))
        self.hist_header_frame = hist_header

        self.hist_title = tk.Label(
            hist_header,
            text="History",
            font=("Segoe UI Semibold", 11),
        )
        self.hist_title.pack(side=tk.LEFT)

        self.clear_hist_btn = HoverButton(
            hist_header,
            text="Clear",
            font=("Segoe UI", 9),
            padx=8,
            pady=3,
            command=self._clear_history,
        )
        self.clear_hist_btn.pack(side=tk.RIGHT)
        self._button_roles.append((self.clear_hist_btn, "danger"))

        self.history_listbox = tk.Listbox(
            self.history_frame,
            font=("Segoe UI", 10),
            bd=0,
            highlightthickness=0,
            activestyle="none",
            cursor="hand2",
        )
        self.history_listbox.pack(fill=tk.BOTH, expand=True)
        self.history_listbox.bind("<<ListboxSelect>>", self._on_history_select)

    def _bind_keyboard(self) -> None:
        self.root.bind("<Key>", self._on_key_press)
        self.root.bind("<Return>", lambda _e: self._evaluate())
        self.root.bind("<KP_Enter>", lambda _e: self._evaluate())
        self.root.bind("<BackSpace>", lambda _e: self._backspace())
        self.root.bind("<Escape>", lambda _e: self._clear_all())
        self.root.bind("<Delete>", lambda _e: self._clear_entry())
        self.root.bind("<Control-c>", lambda _e: self._copy_result())
        self.root.bind("<Control-h>", lambda _e: self._toggle_history())
        self.root.bind("<Control-t>", lambda _e: self._toggle_theme())

    def _on_key_press(self, event: tk.Event) -> None:
        if event.state & 0x4:  # Ignore Ctrl combinations handled separately
            return
        ch = event.char
        if not ch:
            return
        if ch.isdigit():
            self._append_digit(ch)
        elif ch == ".":
            self._append_decimal()
        elif ch == "+":
            self._append_operator("+")
        elif ch == "-":
            self._append_operator("−")
        elif ch == "*":
            self._append_operator("×")
        elif ch == "/":
            self._append_operator("÷")
        elif ch == "^":
            self._append_operator("^")
        elif ch == "%":
            self._apply_percent()
        elif ch in ("(", ")"):
            self._append_paren(ch)
        elif ch == "=":
            self._evaluate()

    # ------------------------------------------------------------------
    # Input & calculation actions
    # ------------------------------------------------------------------
    def _reset_if_error(self) -> None:
        if self.has_error:
            self.expression = ""
            self.display_text = "0"
            self.has_error = False
            self.just_evaluated = False

    def _append_digit(self, digit: str) -> None:
        self._reset_if_error()
        if self.just_evaluated:
            self.expression = ""
            self.display_text = digit
            self.just_evaluated = False
        elif self.display_text == "0":
            self.display_text = digit
        elif self.expression.endswith(")"):
            self.expression += "×"
            self.display_text = digit
        else:
            self.display_text += digit
        self._update_display()

    def _append_decimal(self) -> None:
        self._reset_if_error()
        if self.just_evaluated:
            self.expression = ""
            self.display_text = "0."
            self.just_evaluated = False
        elif "." not in self.display_text:
            if not self.display_text:
                self.display_text = "0."
            else:
                self.display_text += "."
        self._update_display()

    def _append_operator(self, op: str) -> None:
        self._reset_if_error()
        operators = ("+", "−", "×", "÷", "^")

        if self.just_evaluated:
            self.expression = f"{self.display_text} {op} "
            self.display_text = ""
            self.just_evaluated = False
        elif self.display_text:
            self.expression += f"{self.display_text} {op} "
            self.display_text = ""
        elif self.expression.rstrip().endswith(operators):
            self.expression = self.expression.rstrip()[:-1] + f"{op} "
        elif self.expression.endswith(")"):
            self.expression += f" {op} "
        elif not self.expression:
            self.expression = f"0 {op} "
        self._update_display()

    def _append_paren(self, paren: str) -> None:
        self._reset_if_error()
        if paren == "(":
            if self.just_evaluated:
                self.expression = "("
                self.display_text = ""
                self.just_evaluated = False
            elif self.display_text and self.display_text != "0":
                self.expression += f"{self.display_text} × ("
                self.display_text = ""
            elif self.expression.endswith(")"):
                self.expression += " × ("
            else:
                self.expression += "("
                if self.display_text == "0":
                    self.display_text = ""
        else:
            open_count = self.expression.count("(") - self.expression.count(")")
            if open_count <= 0:
                return
            if self.display_text:
                self.expression += f"{self.display_text})"
                self.display_text = ""
            elif self.expression.endswith(("+", "−", "×", "÷", "^", " ", "(")):
                return
            else:
                self.expression += ")"
        self._update_display()

    def _append_function(self, func_prefix: str) -> None:
        self._reset_if_error()
        if self.just_evaluated:
            self.expression = f"{func_prefix}{self.display_text})"
            self.display_text = ""
            self.just_evaluated = False
        elif self.display_text and self.display_text != "0":
            self.expression += f"{self.display_text} × {func_prefix}"
            self.display_text = ""
        else:
            self.expression += func_prefix
            self.display_text = ""
        self._update_display()

    def _append_constant(self, symbol: str) -> None:
        self._reset_if_error()
        if self.just_evaluated:
            self.expression = ""
            self.just_evaluated = False
        if self.display_text and self.display_text != "0":
            self.expression += f"{self.display_text} × "
        self.display_text = symbol
        self._update_display()

    def _toggle_sign(self) -> None:
        self._reset_if_error()
        if not self.display_text or self.display_text == "0":
            return
        if self.display_text.startswith("-"):
            self.display_text = self.display_text[1:]
        else:
            self.display_text = "-" + self.display_text
        self._update_display()

    def _apply_percent(self) -> None:
        self._reset_if_error()
        target = self.display_text or "0"
        try:
            val = float(self.engine.evaluate(target, record_history=False))
            # Standard calculator behavior: if an expression like "200 + " is pending,
            # compute 200 * (val / 100); otherwise divide by 100.
            base_expr = self.expression.strip()
            if base_expr and base_expr[-1] in ("+", "−") and len(base_expr) > 1:
                base_val = float(
                    self.engine.evaluate(base_expr[:-1], record_history=False)
                )
                pct_val = base_val * (val / 100.0)
            else:
                pct_val = val / 100.0
            self.display_text = self.engine.format_number(pct_val)
        except CalculationError as exc:
            self._show_error(str(exc))
            return
        self._update_display()

    def _apply_unary_expression(self, op_name: str) -> None:
        self._reset_if_error()
        target = self.display_text or "0"
        mapping = {
            "square": f"({target})^2",
            "sqrt": f"sqrt({target})",
            "inv": f"1/({target})",
            "fact": f"fact({target})",
            "abs": f"abs({target})",
        }
        expr = mapping[op_name]
        try:
            self.display_text = self.engine.evaluate(expr, record_history=False)
            if self.just_evaluated:
                self.expression = ""
                self.just_evaluated = False
        except CalculationError as exc:
            self._show_error(str(exc))
            return
        self._update_display()

    def _backspace(self) -> None:
        if self.has_error:
            self._clear_all()
            return
        if self.just_evaluated:
            self.expression = ""
            self.just_evaluated = False
            self._update_display()
            return

        if self.display_text:
            self.display_text = self.display_text[:-1]
            if self.display_text in ("", "-"):
                self.display_text = "0" if not self.expression else ""
        elif self.expression:
            self.expression = self.expression.rstrip()
            if self.expression.endswith(("+", "−", "×", "÷", "^")):
                self.expression = self.expression[:-1].rstrip()
            else:
                self.expression = self.expression[:-1]
        self._update_display()

    def _clear_entry(self) -> None:
        if self.has_error or self.just_evaluated:
            self._clear_all()
            return
        self.display_text = "0" if not self.expression else ""
        self._update_display()

    def _clear_all(self) -> None:
        self.expression = ""
        self.display_text = "0"
        self.just_evaluated = False
        self.has_error = False
        self._update_display()

    def _evaluate(self) -> None:
        if self.has_error:
            return
        full_expr = (self.expression + self.display_text).strip()
        if not full_expr:
            return

        # Clean trailing operator if user presses '=' prematurely
        while full_expr and full_expr[-1] in ("+", "−", "×", "÷", "^"):
            full_expr = full_expr[:-1].strip()
        if not full_expr:
            return

        try:
            result = self.engine.evaluate(full_expr, record_history=True)
        except CalculationError as exc:
            self._show_error(str(exc))
            return

        self.expression = f"{full_expr} ="
        self.display_text = result
        self.just_evaluated = True
        self._refresh_history_list()
        self._update_display()

    def _show_error(self, message: str) -> None:
        self.has_error = True
        self.just_evaluated = False
        self.display_text = message
        self._update_display()

    # ------------------------------------------------------------------
    # Memory operations
    # ------------------------------------------------------------------
    def _current_value_text(self) -> str:
        if self.has_error:
            return "0"
        if self.display_text:
            return self.display_text
        if self.expression:
            return self.expression.rstrip(" +−×÷^=")
        return "0"

    def _mem_clear(self) -> None:
        self.engine.memory_clear()
        self._update_display()

    def _mem_recall(self) -> None:
        if not self.engine.has_memory:
            return
        self._reset_if_error()
        self.display_text = self.engine.memory_recall()
        self.just_evaluated = False
        self._update_display()

    def _mem_add(self) -> None:
        try:
            self.engine.memory_add(self._current_value_text())
        except CalculationError as exc:
            self._show_error(str(exc))
            return
        self.just_evaluated = True
        self._update_display()

    def _mem_subtract(self) -> None:
        try:
            self.engine.memory_subtract(self._current_value_text())
        except CalculationError as exc:
            self._show_error(str(exc))
            return
        self.just_evaluated = True
        self._update_display()

    def _mem_store(self) -> None:
        try:
            self.engine.memory_store(self._current_value_text())
        except CalculationError as exc:
            self._show_error(str(exc))
            return
        self.just_evaluated = True
        self._update_display()

    # ------------------------------------------------------------------
    # View & theme toggles
    # ------------------------------------------------------------------
    def _toggle_mode(self) -> None:
        self.scientific_mode = not self.scientific_mode
        if self.scientific_mode:
            self.mode_btn.configure(text="Scientific ▴")
            self.angle_btn.pack(side=tk.LEFT, padx=(6, 0))
            self.sci_frame.pack(fill=tk.X, pady=(0, 6), before=self.std_frame)
            self._resize_window(min_width=440 if not self.history_visible else 690, height=700)
        else:
            self.mode_btn.configure(text="Standard ▾")
            self.angle_btn.pack_forget()
            self.sci_frame.pack_forget()
            self._resize_window(min_width=380 if not self.history_visible else 630, height=600)

    def _toggle_angle_unit(self) -> None:
        self.engine.angle_unit = "RAD" if self.engine.angle_unit == "DEG" else "DEG"
        self.angle_btn.configure(text=self.engine.angle_unit)

    def _toggle_history(self) -> None:
        self.history_visible = not self.history_visible
        if self.history_visible:
            self.history_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(12, 0))
            self._refresh_history_list()
            target_w = (440 if self.scientific_mode else 380) + 250
            self._resize_window(min_width=target_w, height=self.root.winfo_height())
        else:
            self.history_frame.pack_forget()
            target_w = 440 if self.scientific_mode else 380
            self._resize_window(min_width=target_w, height=self.root.winfo_height())

    def _resize_window(self, min_width: int, height: int) -> None:
        cur_h = max(height, 560)
        self.root.geometry(f"{min_width}x{cur_h}")

    def _toggle_theme(self) -> None:
        self.theme_name = "light" if self.theme_name == "dark" else "dark"
        self.theme_btn.configure(text="🌙 Dark" if self.theme_name == "light" else "☀ Light")
        self._apply_theme()

    def _apply_theme(self) -> None:
        p = THEMES[self.theme_name]
        self.root.configure(bg=p["bg"])
        for frame in (
            self.main_container,
            self.calc_frame,
            self.header_frame,
            self.memory_frame,
            self.keypad_container,
            self.sci_frame,
            self.std_frame,
            self.history_frame,
            self.hist_header_frame,
        ):
            frame.configure(bg=p["bg"])

        self.display_card.configure(bg=p["display_bg"])
        self.top_meta_frame.configure(bg=p["display_bg"])
        self.expr_label.configure(bg=p["display_bg"], fg=p["text_secondary"])
        self.result_label.configure(bg=p["display_bg"], fg=p["text_primary"])
        self.status_label.configure(bg=p["display_bg"], fg=p["text_muted"])
        self.mem_badge.configure(bg=p["mem_badge"], fg=p["op_fg"])
        self.hist_title.configure(bg=p["bg"], fg=p["text_primary"])
        self.history_listbox.configure(
            bg=p["surface"],
            fg=p["text_primary"],
            selectbackground=p["accent"],
            selectforeground=p["accent_fg"],
        )

        role_map = {
            "num": (p["btn_num"], p["btn_num_hover"], p["btn_num_active"], p["text_primary"]),
            "fn": (p["btn_fn"], p["btn_fn_hover"], p["btn_fn_active"], p["text_primary"]),
            "op": (p["btn_op"], p["btn_op_hover"], p["btn_op_active"], p["op_fg"]),
            "accent": (p["accent"], p["accent_hover"], p["accent_active"], p["accent_fg"]),
            "danger": (p["btn_fn"], p["btn_fn_hover"], p["btn_fn_active"], p["danger_fg"]),
        }
        for btn, role in self._button_roles:
            btn.set_palette(*role_map[role])

    def _update_display(self) -> None:
        shown_result = self.display_text if self.display_text else "0"
        self.result_var.set(shown_result)

        # Dynamically shrink font size for long numbers or error messages
        length = len(shown_result)
        if self.has_error:
            font_size = 18
        elif length > 16:
            font_size = 20
        elif length > 11:
            font_size = 26
        else:
            font_size = 32
        self.result_label.configure(font=("Segoe UI Semibold", font_size))

        p = THEMES[self.theme_name]
        self.result_label.configure(fg=p["danger_fg"] if self.has_error else p["text_primary"])
        self.expr_label.configure(text=self.expression)

        if self.engine.has_memory:
            self.mem_badge.configure(text=f"M = {self.engine.memory_recall()}")
        else:
            self.mem_badge.configure(text="")

        for key in ("MC", "MR"):
            state = tk.NORMAL if self.engine.has_memory else tk.DISABLED
            self._mem_buttons[key].configure(state=state)

    def _refresh_history_list(self) -> None:
        self.history_listbox.delete(0, tk.END)
        if not self.engine.history:
            self.history_listbox.insert(tk.END, "  No calculations yet")
            return
        for item in self.engine.history:
            self.history_listbox.insert(tk.END, f"  {item.expression} = {item.result}")

    def _on_history_select(self, _event: tk.Event) -> None:
        selection = self.history_listbox.curselection()
        if not selection or not self.engine.history:
            return
        idx = selection[0]
        if idx >= len(self.engine.history):
            return
        item = self.engine.history[idx]
        self.expression = f"{item.expression} ="
        self.display_text = item.result
        self.has_error = False
        self.just_evaluated = True
        self._update_display()

    def _clear_history(self) -> None:
        self.engine.history.clear()
        self._refresh_history_list()

    def _copy_result(self) -> None:
        if self.has_error:
            return
        text = self.result_var.get()
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status_label.configure(text=f"Copied '{text}' to clipboard")
        self.root.after(1800, lambda: self.status_label.configure(text="Click result to copy"))


def _enable_hidpi_awareness() -> None:
    """Enable sharp text rendering on high-DPI Windows displays."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def main() -> None:
    _enable_hidpi_awareness()
    root = tk.Tk()
    CalculatorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
