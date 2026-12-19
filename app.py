"""
Default of Credit Card Clients Analysis - Interactive GUI
-----------------------------------------------------------
Tkinter desktop application (v2.0) built to accompany
`Default_of_Credit_Card_Clients_Analysis.ipynb`.

IMPORTANT: The dataset-loading logic below is intentionally identical to the
notebook's loading cell so that both deliverables read the same file, apply
the same column standardization, and therefore always produce the same
numbers. Keep the dataset in the same `dataset/` folder used by the notebook.

Run with:
    python app.py
(or simply press the green Run button in PyCharm)
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------------------
# Part 2 (shared with the notebook) - Load the Dataset
# ---------------------------------------------------------------------------


def load_dataset(path=None):
    """Load the dataset using the exact same search order and column
    standardization as the Jupyter notebook, so both deliverables agree."""

    possible_files = [
        Path("dataset/default of credit card clients.csv"),
        Path("dataset/kewan_ex.csv"),
        Path("default of credit card clients.csv"),
        Path("kewan_ex.csv"),
        Path("dataset/default of credit card clients.xls"),
        Path("default of credit card clients.xls"),
        Path("dataset/default of credit card clients.xlsx"),
        # same folder as this script (works wherever PyCharm starts the app)
        Path(__file__).parent / "DATASET" / "default of credit card clients.csv",
        Path(__file__).parent / "dataset" / "default of credit card clients.csv",
    ]

    df = None
    source_note = ""

    if path is not None:
        file_path = Path(path)
    else:
        file_path = next((p for p in possible_files if p.exists()), None)

    if file_path is not None:
        if file_path.suffix.lower() in [".xls", ".xlsx"]:
            try:
                df = pd.read_excel(file_path, header=1)
            except Exception:
                df = pd.read_excel(file_path)
        else:
            df = pd.read_csv(file_path)
        source_note = f"Loaded from: {file_path}"

    if df is None:
        return None, "No dataset found."

    df.columns = [str(c).strip() for c in df.columns]

    # Standardize the target variable name (same candidates as the notebook).
    target_candidates = [
        "default payment next month",
        "default_payment_next_month",
        "default payment",
        "default",
    ]
    lower_columns = {str(c).strip().lower(): c for c in df.columns}
    for candidate in target_candidates:
        if candidate in lower_columns:
            old_name = lower_columns[candidate]
            if old_name != "default":
                df = df.rename(columns={old_name: "default"})
            break

    if "ID" in df.columns:
        df = df.set_index("ID")

    return df, source_note


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def make_table(parent, height=8):
    """A scrollable table (Treeview) packed into `parent`."""
    frame = ttk.Frame(parent)
    tree = ttk.Treeview(frame, show="headings", height=height)
    vs = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    hs = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
    tree.grid(row=0, column=0, sticky="nsew")
    vs.grid(row=0, column=1, sticky="ns")
    hs.grid(row=1, column=0, sticky="ew")
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    return frame, tree


def fill_table(tree, frame_df, keep_index=False):
    """Show a DataFrame inside a Treeview."""
    d = frame_df.reset_index() if keep_index else frame_df.copy()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = [" ".join(str(x) for x in col).strip() for col in d.columns]
    d.columns = [str(c) for c in d.columns]
    tree.delete(*tree.get_children())
    tree["columns"] = list(d.columns)
    for col in d.columns:
        tree.heading(col, text=col)
        tree.column(col, width=max(80, min(160, len(col) * 9 + 20)), anchor="center")
    for row in d.itertuples(index=False):
        vals = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                vals.append(f"{v:,.4g}" if abs(v) < 1e-3 else f"{v:,.2f}")
            else:
                vals.append(str(v))
        tree.insert("", "end", values=vals)


def to_float(text, name):
    try:
        return float(str(text).replace(",", "").strip())
    except ValueError:
        messagebox.showerror("Invalid input", f"'{text}' is not a valid number for {name}.")
        return None


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Credit Card Default — Statistical Analysis GUI")
        self.geometry("1250x820")
        self.minsize(1000, 700)

        self.df = None
        self.numeric_columns = []

        self._build_header()
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        self.tab1 = ttk.Frame(self.nb)
        self.tab2 = ttk.Frame(self.nb)
        self.tab3 = ttk.Frame(self.nb)
        self.tab4 = ttk.Frame(self.nb)
        self.nb.add(self.tab1, text="  Data Explorer  ")
        self.nb.add(self.tab2, text="  Descriptive & Visuals  ")
        self.nb.add(self.tab3, text="  Probability Calculator  ")
        self.nb.add(self.tab4, text="  Hypothesis Testing Lab  ")

        self._build_tab1()
        self._build_tab2()
        self._build_tab3()
        self._build_tab4()

        self.status = ttk.Label(
            self, text="v2.0 GUI — companion to the statistical analysis notebook.",
            anchor="w", relief="sunken",
        )
        self.status.pack(fill="x", side="bottom")

        self._load_default()

    # ------------------------------------------------------------------ header
    def _build_header(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=8, pady=8)
        ttk.Label(
            bar, text="Default of Credit Card Clients — Interactive Analysis",
            font=("Segoe UI", 15, "bold"),
        ).pack(side="left")
        ttk.Button(bar, text="Load dataset…", command=self._choose_file).pack(side="right")
        self.source_lbl = ttk.Label(bar, text="", foreground="#555")
        self.source_lbl.pack(side="right", padx=10)

    def _load_default(self):
        df, note = load_dataset()
        if df is None:
            self.source_lbl.config(text="No dataset found")
            messagebox.showwarning(
                "No dataset found",
                "Place the dataset CSV/XLS inside a `dataset/` folder next to this file "
                "(same location the notebook expects), or use 'Load dataset…'.",
            )
            return
        self._set_data(df, note)

    def _choose_file(self):
        path = filedialog.askopenfilename(
            title="Choose dataset",
            filetypes=[("Data files", "*.csv *.xls *.xlsx"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            df, note = load_dataset(path)
        except Exception as exc:
            messagebox.showerror("Could not read file", str(exc))
            return
        if df is not None:
            self._set_data(df, note)

    def _set_data(self, df, note):
        self.df = df
        self.numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
        self.source_lbl.config(text=note)
        self._refresh_tab1()
        self._refresh_tab2()
        self._refresh_tab3()
        self._refresh_tab4()

    def _need_data(self):
        if self.df is None:
            messagebox.showinfo("No data", "Load a dataset first.")
            return False
        return True

    # ------------------------------------------------------------------ Tab 1
    def _build_tab1(self):
        t = self.tab1
        top = ttk.Frame(t)
        top.pack(fill="x", padx=10, pady=8)
        self.obs_lbl = ttk.Label(top, font=("Segoe UI", 11, "bold"))
        self.obs_lbl.pack(side="left", padx=(0, 30))
        self.var_lbl = ttk.Label(top, font=("Segoe UI", 11, "bold"))
        self.var_lbl.pack(side="left", padx=(0, 30))
        self.dup_lbl = ttk.Label(top, font=("Segoe UI", 11, "bold"))
        self.dup_lbl.pack(side="left")

        ttk.Label(t, text="Dataset Preview (first 20 rows)", font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=10)
        f, self.preview_tree = make_table(t, height=6)
        f.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        ttk.Label(t, text="Summary Table", font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=10)
        f, self.summary_tree = make_table(t, height=6)
        f.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        self.missing_lbl = ttk.Label(t, text="", font=("Segoe UI", 10, "bold"))
        self.missing_lbl.pack(anchor="w", padx=10)

        box = ttk.LabelFrame(t, text="Variable Selector & Outlier Filter")
        box.pack(fill="x", padx=10, pady=8)
        ttk.Label(box, text="Numeric variable:").grid(row=0, column=0, padx=6, pady=6, sticky="e")
        self.f_var = ttk.Combobox(box, state="readonly", width=22)
        self.f_var.grid(row=0, column=1, padx=6)
        self.f_var.bind("<<ComboboxSelected>>", lambda e: self._reset_filter())
        ttk.Label(box, text="Keep rows between:").grid(row=0, column=2, padx=6, sticky="e")
        self.f_min = ttk.Entry(box, width=14)
        self.f_min.grid(row=0, column=3)
        ttk.Label(box, text="and").grid(row=0, column=4, padx=4)
        self.f_max = ttk.Entry(box, width=14)
        self.f_max.grid(row=0, column=5)
        ttk.Button(box, text="Apply filter", command=self._apply_filter).grid(row=0, column=6, padx=8)
        ttk.Button(box, text="Reset", command=self._reset_filter).grid(row=0, column=7)
        self.f_result = ttk.Label(box, text="")
        self.f_result.grid(row=1, column=0, columnspan=8, sticky="w", padx=6, pady=(0, 4))
        f, self.filter_tree = make_table(box, height=2)
        f.grid(row=2, column=0, columnspan=8, sticky="ew", padx=6, pady=(0, 6))
        box.columnconfigure(7, weight=1)

    def _refresh_tab1(self):
        df = self.df
        self.obs_lbl.config(text=f"Observations: {df.shape[0]:,}")
        self.var_lbl.config(text=f"Variables: {df.shape[1]:,}")
        self.dup_lbl.config(text=f"Duplicate rows: {df.duplicated().sum():,}")
        fill_table(self.preview_tree, df.head(20), keep_index=True)
        fill_table(self.summary_tree, df.describe().T, keep_index=True)
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if missing.empty:
            self.missing_lbl.config(text="Missing values: none detected ✔", foreground="#1a7f37")
        else:
            txt = ", ".join(f"{k}: {v}" for k, v in missing.items())
            self.missing_lbl.config(text=f"Missing values — {txt}", foreground="#b42318")
        self.f_var["values"] = self.numeric_columns
        if self.numeric_columns:
            self.f_var.set(self.numeric_columns[0])
            self._reset_filter()

    def _reset_filter(self):
        if self.df is None or not self.f_var.get():
            return
        col = self.f_var.get()
        self.f_min.delete(0, "end")
        self.f_min.insert(0, str(float(self.df[col].min())))
        self.f_max.delete(0, "end")
        self.f_max.insert(0, str(float(self.df[col].max())))
        self._apply_filter()

    def _apply_filter(self):
        if not self._need_data():
            return
        col = self.f_var.get()
        lo, hi = to_float(self.f_min.get(), "minimum"), to_float(self.f_max.get(), "maximum")
        if lo is None or hi is None:
            return
        filtered = self.df[(self.df[col] >= lo) & (self.df[col] <= hi)]
        self.f_result.config(text=f"Rows after filter: {len(filtered):,} / {len(self.df):,}")
        fill_table(self.filter_tree, filtered[[col]].describe().T, keep_index=True)

    # ------------------------------------------------------------------ Tab 2
    def _build_tab2(self):
        t = self.tab2
        # Group-comparison table lives at the BOTTOM (it has many columns and
        # would otherwise squeeze the chart out of view if placed at the side).
        bottom = ttk.Frame(t)
        bottom.pack(side="bottom", fill="x", padx=10, pady=(0, 8))
        ttk.Label(
            bottom, text="Default vs. Non-default — group comparison (mean / median / std)",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")
        f, self.group_tree = make_table(bottom, height=3)
        f.pack(fill="x")

        side = ttk.Frame(t)
        side.pack(side="left", fill="y", padx=10, pady=10)

        ttk.Label(side, text="Chart type", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.chart_type = tk.StringVar(value="Histogram")
        for name in ["Histogram", "Box Plot", "Bar Chart", "Scatter Plot", "Correlation Heatmap"]:
            ttk.Radiobutton(side, text=name, variable=self.chart_type, value=name).pack(anchor="w")

        ttk.Label(side, text="\nVariable (hist / box / bar)").pack(anchor="w")
        self.c_var = ttk.Combobox(side, state="readonly", width=24)
        self.c_var.pack(anchor="w")
        ttk.Label(side, text="X variable (scatter)").pack(anchor="w", pady=(8, 0))
        self.c_x = ttk.Combobox(side, state="readonly", width=24)
        self.c_x.pack(anchor="w")
        ttk.Label(side, text="Y variable (scatter)").pack(anchor="w", pady=(8, 0))
        self.c_y = ttk.Combobox(side, state="readonly", width=24)
        self.c_y.pack(anchor="w")

        self.split_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(side, text="Box plot: split by default status", variable=self.split_var).pack(anchor="w", pady=8)
        ttk.Button(side, text="Draw chart", command=self._draw_chart).pack(fill="x", pady=4)

        self.fig = Figure(figsize=(8, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=t)
        self.canvas.get_tk_widget().pack(side="right", fill="both", expand=True, padx=10, pady=10)
        # redraw whenever the user opens this tab (the canvas has no size while hidden)
        self.nb.bind("<<NotebookTabChanged>>", self._on_tab_changed)

    def _refresh_tab2(self):
        df = self.df
        all_cols = df.select_dtypes(include=["number", "object"]).columns.tolist()
        self.c_var["values"] = all_cols
        self.c_var.set(self.numeric_columns[0] if self.numeric_columns else "")
        self.c_x["values"] = self.numeric_columns
        self.c_y["values"] = self.numeric_columns
        if self.numeric_columns:
            self.c_x.set(self.numeric_columns[0])
            self.c_y.set(self.numeric_columns[min(1, len(self.numeric_columns) - 1)])
        self.split_var.set("default" in df.columns)
        if "default" in df.columns:
            cols = [c for c in ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1"] if c in df.columns]
            if cols:
                grouped = df.groupby("default")[cols].agg(["mean", "median", "std"])
                fill_table(self.group_tree, grouped, keep_index=True)
        self._draw_chart()

    def _on_tab_changed(self, _event=None):
        if self.df is not None and self.nb.select() == str(self.tab2):
            self.update_idletasks()
            self._draw_chart()

    def _draw_chart(self):
        if not self._need_data():
            return
        df, kind = self.df, self.chart_type.get()
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        var = self.c_var.get()
        try:
            if kind in ("Histogram", "Box Plot") and var not in self.numeric_columns:
                messagebox.showinfo("Numeric variable needed", f"'{var}' is not numeric. Pick a numeric variable.")
                return
            if kind == "Histogram":
                sns.histplot(df[var].dropna(), kde=True, ax=ax)
                ax.set_title(f"Histogram of {var}")
            elif kind == "Box Plot":
                if self.split_var.get() and "default" in df.columns:
                    sns.boxplot(data=df, x="default", y=var, ax=ax)
                else:
                    sns.boxplot(y=df[var].dropna(), ax=ax)
                ax.set_title(f"Box Plot of {var}")
            elif kind == "Bar Chart":
                counts = df[var].value_counts().head(20).sort_index()
                ax.bar(counts.index.astype(str), counts.values)
                ax.set_title(f"Frequency of {var} (top 20 values)")
                ax.tick_params(axis="x", rotation=45)
            elif kind == "Scatter Plot":
                x_var, y_var = self.c_x.get(), self.c_y.get()
                hue = "default" if "default" in df.columns else None
                data = df.sample(min(len(df), 5000), random_state=1)
                sns.scatterplot(data=data, x=x_var, y=y_var, hue=hue, alpha=0.5, ax=ax)
                ax.set_title(f"{y_var} vs {x_var}")
            else:
                corr = df[self.numeric_columns].corr()
                sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax,
                            xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.8})
                ax.tick_params(labelsize=6)
                ax.set_title("Correlation Heatmap")
            self.fig.tight_layout()
            self.canvas.draw()
        except Exception as exc:
            messagebox.showerror("Could not draw chart", str(exc))

    # ------------------------------------------------------------------ Tab 3
    def _build_tab3(self):
        t = self.tab3
        pad = dict(padx=12, pady=4)

        box = ttk.LabelFrame(t, text="Basic Probability")
        box.pack(fill="x", padx=10, pady=8)
        self.p_def_lbl = ttk.Label(box, font=("Segoe UI", 11))
        self.p_def_lbl.pack(anchor="w", **pad)
        self.p_non_lbl = ttk.Label(box, font=("Segoe UI", 11))
        self.p_non_lbl.pack(anchor="w", **pad)

        box = ttk.LabelFrame(t, text="Joint probability — P(default ∩ selected condition)")
        box.pack(fill="x", padx=10, pady=8)
        ttk.Label(box, text="Categorical variable:").grid(row=0, column=0, **pad)
        self.j_var = ttk.Combobox(box, state="readonly", width=16)
        self.j_var.grid(row=0, column=1, **pad)
        self.j_var.bind("<<ComboboxSelected>>", lambda e: self._joint_values())
        ttk.Label(box, text="Value:").grid(row=0, column=2, **pad)
        self.j_val = ttk.Combobox(box, state="readonly", width=10)
        self.j_val.grid(row=0, column=3, **pad)
        ttk.Button(box, text="Calculate", command=self._calc_joint).grid(row=0, column=4, **pad)
        self.joint_lbl = ttk.Label(box, font=("Segoe UI", 11, "bold"))
        self.joint_lbl.grid(row=1, column=0, columnspan=5, sticky="w", **pad)

        box = ttk.LabelFrame(t, text="Conditional probability — P(default | prior payment delay)")
        box.pack(fill="x", padx=10, pady=8)
        ttk.Label(box, text="Delay threshold (PAY_x > threshold counts as a delay):").grid(row=0, column=0, **pad)
        self.thr = tk.IntVar(value=0)
        ttk.Spinbox(box, from_=0, to=8, textvariable=self.thr, width=5).grid(row=0, column=1, **pad)
        ttk.Button(box, text="Calculate", command=self._calc_cond).grid(row=0, column=2, **pad)
        self.cond_lbl = ttk.Label(box, font=("Segoe UI", 11, "bold"))
        self.cond_lbl.grid(row=1, column=0, columnspan=3, sticky="w", **pad)

        box = ttk.LabelFrame(t, text="Bernoulli & Binomial distributions")
        box.pack(fill="x", padx=10, pady=8)
        self.bern_lbl = ttk.Label(box, font=("Segoe UI", 11))
        self.bern_lbl.grid(row=0, column=0, columnspan=5, sticky="w", **pad)
        ttk.Label(box, text="Binomial sample size (n):").grid(row=1, column=0, **pad)
        self.n_ent = ttk.Entry(box, width=8)
        self.n_ent.insert(0, "100")
        self.n_ent.grid(row=1, column=1, **pad)
        ttk.Label(box, text="P(X ≤ k), k =").grid(row=1, column=2, **pad)
        self.k_ent = ttk.Entry(box, width=8)
        self.k_ent.insert(0, "20")
        self.k_ent.grid(row=1, column=3, **pad)
        ttk.Button(box, text="Calculate", command=self._calc_binom).grid(row=1, column=4, **pad)
        self.binom_lbl = ttk.Label(box, font=("Segoe UI", 11, "bold"))
        self.binom_lbl.grid(row=2, column=0, columnspan=5, sticky="w", **pad)

        box = ttk.LabelFrame(t, text="Normal approximation — P(variable > threshold)")
        box.pack(fill="x", padx=10, pady=8)
        ttk.Label(box, text="Variable:").grid(row=0, column=0, **pad)
        self.nv = ttk.Combobox(box, state="readonly", width=18)
        self.nv.grid(row=0, column=1, **pad)
        self.nv.bind("<<ComboboxSelected>>", lambda e: self._norm_default())
        ttk.Label(box, text="Threshold:").grid(row=0, column=2, **pad)
        self.nt = ttk.Entry(box, width=14)
        self.nt.grid(row=0, column=3, **pad)
        ttk.Button(box, text="Calculate", command=self._calc_norm).grid(row=0, column=4, **pad)
        self.norm_lbl = ttk.Label(box, font=("Segoe UI", 11, "bold"))
        self.norm_lbl.grid(row=1, column=0, columnspan=5, sticky="w", **pad)

    def _refresh_tab3(self):
        df = self.df
        has_t = "default" in df.columns
        if has_t:
            p = df["default"].mean()
            self.p_def_lbl.config(text=f"P(default) = {p:.4f}  ({p*100:.2f}%)")
            self.p_non_lbl.config(text=f"P(non-default) = {1-p:.4f}  ({(1-p)*100:.2f}%)")
            self.bern_lbl.config(text=f"Bernoulli (single client): E[X] = {p:.4f},  Var(X) = {p*(1-p):.4f}")
        else:
            self.p_def_lbl.config(text="No `default` column found — probability section needs the target column.")
            self.p_non_lbl.config(text="")
        cats = [c for c in ["SEX", "EDUCATION", "MARRIAGE"] if c in df.columns]
        self.j_var["values"] = cats
        if cats:
            self.j_var.set(cats[0])
            self._joint_values()
        nums = [c for c in ["LIMIT_BAL"] + self.numeric_columns if c in df.columns]
        nums = list(dict.fromkeys(nums))
        self.nv["values"] = nums
        if nums:
            self.nv.set(nums[0])
            self._norm_default()
        if has_t:
            self._calc_cond()
            self._calc_binom()

    def _joint_values(self):
        col = self.j_var.get()
        vals = sorted(self.df[col].dropna().unique().tolist())
        self._joint_raw = vals
        self.j_val["values"] = [str(v) for v in vals]
        if vals:
            self.j_val.current(0)

    def _calc_joint(self):
        if not self._need_data() or "default" not in self.df.columns or not self.j_var.get():
            return
        col, idx = self.j_var.get(), self.j_val.current()
        val = self._joint_raw[idx]
        p = ((self.df["default"] == 1) & (self.df[col] == val)).mean()
        self.joint_lbl.config(text=f"P(default ∩ {col} = {val}) = {p:.4f}  ({p*100:.2f}%)")

    def _calc_cond(self):
        if not self._need_data() or "default" not in self.df.columns:
            return
        cols = [c for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"] if c in self.df.columns]
        if not cols:
            self.cond_lbl.config(text="No PAY_x columns found.")
            return
        try:
            thr = int(self.thr.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("Invalid input", "Threshold must be a whole number.")
            return
        has_delay = (self.df[cols] > thr).any(axis=1)
        if has_delay.sum() == 0:
            self.cond_lbl.config(text="No client has a delay above this threshold.")
            return
        p = self.df.loc[has_delay, "default"].mean()
        self.cond_lbl.config(text=f"P(default | delay) = {p:.4f}  ({p*100:.2f}%)    [{int(has_delay.sum()):,} clients]")

    def _calc_binom(self):
        if not self._need_data() or "default" not in self.df.columns:
            return
        n, k = to_float(self.n_ent.get(), "n"), to_float(self.k_ent.get(), "k")
        if n is None or k is None:
            return
        if n < 1 or k < 0 or int(n) != n or int(k) != k:
            messagebox.showerror("Invalid input", "n must be a whole number ≥ 1 and k a whole number ≥ 0.")
            return
        n, k = int(n), int(k)
        p = self.df["default"].mean()
        self.binom_lbl.config(
            text=f"E[X] = {n*p:.2f},  Var(X) = {n*p*(1-p):.2f},  P(X ≤ {k}) = {stats.binom.cdf(k, n=n, p=p):.4f}"
        )

    def _norm_default(self):
        col = self.nv.get()
        self.nt.delete(0, "end")
        self.nt.insert(0, f"{self.df[col].mean():.2f}")

    def _calc_norm(self):
        if not self._need_data() or not self.nv.get():
            return
        thr = to_float(self.nt.get(), "threshold")
        if thr is None:
            return
        col = self.nv.get()
        m, s = self.df[col].mean(), self.df[col].std()
        p = 1 - stats.norm.cdf(thr, loc=m, scale=s)
        self.norm_lbl.config(text=f"P({col} > {thr:,.0f}) = {p:.4f}     (mean = {m:,.2f}, std = {s:,.2f})")

    # ------------------------------------------------------------------ Tab 4
    TESTS = [
        "One-Sample T-Test",
        "Independent Two-Sample T-Test (Welch)",
        "Chi-Square Test of Independence",
        "One-Way ANOVA",
        "Spearman Correlation",
    ]

    def _build_tab4(self):
        t = self.tab4
        top = ttk.Frame(t)
        top.pack(fill="x", padx=10, pady=10)
        ttk.Label(top, text="Significance level (α):").grid(row=0, column=0, padx=6, pady=4, sticky="e")
        self.alpha = ttk.Combobox(top, state="readonly", width=8, values=["0.01", "0.05", "0.10"])
        self.alpha.set("0.05")
        self.alpha.grid(row=0, column=1, padx=6)
        ttk.Label(top, text="Test:").grid(row=0, column=2, padx=6, sticky="e")
        self.test = ttk.Combobox(top, state="readonly", width=40, values=self.TESTS)
        self.test.set(self.TESTS[0])
        self.test.grid(row=0, column=3, padx=6)
        self.test.bind("<<ComboboxSelected>>", lambda e: self._test_params())

        self.params = ttk.LabelFrame(t, text="Parameters")
        self.params.pack(fill="x", padx=10, pady=6)
        ttk.Button(t, text="Run test", command=self._run_test).pack(anchor="w", padx=10, pady=6)

        self.out = tk.Text(t, height=14, wrap="word", font=("Consolas", 11), state="disabled")
        self.out.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.out.tag_configure("reject", foreground="#b42318", font=("Consolas", 11, "bold"))
        self.out.tag_configure("keep", foreground="#1a7f37", font=("Consolas", 11, "bold"))

    def _refresh_tab4(self):
        self._test_params()

    def _test_params(self):
        for w in self.params.winfo_children():
            w.destroy()
        if self.df is None:
            return
        df, test = self.df, self.test.get()
        self.p1 = self.p2 = self.p_mu = None

        def combo(label, values, col, default_idx=0):
            ttk.Label(self.params, text=label).grid(row=0, column=col * 2, padx=6, pady=6, sticky="e")
            cb = ttk.Combobox(self.params, state="readonly", width=22, values=values)
            if values:
                cb.set(values[min(default_idx, len(values) - 1)])
            cb.grid(row=0, column=col * 2 + 1, padx=6)
            return cb

        nums = self.numeric_columns
        small = [c for c in df.columns if df[c].nunique() <= 10]
        if test == "One-Sample T-Test":
            self.p1 = combo("Numeric variable:", nums, 0)
            ttk.Label(self.params, text="Hypothesized mean (μ₀):").grid(row=0, column=2, padx=6, sticky="e")
            self.p_mu = ttk.Entry(self.params, width=14)
            self.p_mu.grid(row=0, column=3, padx=6)
            self.p1.bind("<<ComboboxSelected>>", lambda e: self._mu_default())
            self._mu_default()
        elif test.startswith("Independent"):
            self.p1 = combo("Numeric variable:", nums, 0)
        elif test.startswith("Chi-Square"):
            self.p1 = combo("Categorical variable:", [c for c in small if c != "default"], 0)
        elif test == "One-Way ANOVA":
            self.p1 = combo("Numeric variable:", nums, 0)
            self.p2 = combo("Grouping variable:", small, 1,
                            small.index("EDUCATION") if "EDUCATION" in small else 0)
        else:
            self.p1 = combo("Variable X:", nums, 0, 0)
            self.p2 = combo("Variable Y:", nums, 1, 1)

    def _mu_default(self):
        if self.p_mu is not None and self.p1.get():
            self.p_mu.delete(0, "end")
            self.p_mu.insert(0, f"{self.df[self.p1.get()].mean():.2f}")

    def _write(self, lines, verdict=None):
        self.out.config(state="normal")
        self.out.delete("1.0", "end")
        for ln in lines:
            self.out.insert("end", ln + "\n")
        if verdict:
            tag, text = verdict
            self.out.insert("end", "\n" + text + "\n", tag)
        self.out.config(state="disabled")

    def _interpret(self, p, alpha, h0, h1):
        if p < alpha:
            return ("reject", f"Reject H0  (p = {p:.4e} < α = {alpha}).\n{h1}")
        return ("keep", f"Fail to reject H0  (p = {p:.4e} ≥ α = {alpha}).\n{h0}")

    def _run_test(self):
        if not self._need_data():
            return
        df, test = self.df, self.test.get()
        alpha = float(self.alpha.get())
        try:
            if test == "One-Sample T-Test":
                var = self.p1.get()
                mu0 = to_float(self.p_mu.get(), "μ₀")
                if mu0 is None:
                    return
                t_stat, p = stats.ttest_1samp(df[var].dropna(), mu0)
                self._write(
                    [f"One-Sample T-Test on {var}", f"Sample mean = {df[var].mean():,.2f}", f"t = {t_stat:.4f}, p-value = {p:.4e}"],
                    self._interpret(p, alpha, f"No significant difference between the mean {var} and {mu0}.",
                                    f"The mean {var} is significantly different from {mu0}."))
            elif test.startswith("Independent"):
                if "default" not in df.columns:
                    messagebox.showwarning("Missing column", "Needs a `default` column to form the two groups.")
                    return
                var = self.p1.get()
                g1 = df.loc[df["default"] == 1, var].dropna()
                g0 = df.loc[df["default"] == 0, var].dropna()
                t_stat, p = stats.ttest_ind(g1, g0, equal_var=False)
                self._write(
                    [f"Welch Two-Sample T-Test on {var}",
                     f"Mean ({var} | default=1) = {g1.mean():,.2f}",
                     f"Mean ({var} | default=0) = {g0.mean():,.2f}",
                     f"t = {t_stat:.4f}, p-value = {p:.4e}"],
                    self._interpret(p, alpha, f"No significant difference in {var} between default and non-default clients.",
                                    f"Default and non-default clients have significantly different mean {var}."))
            elif test.startswith("Chi-Square"):
                if "default" not in df.columns:
                    messagebox.showwarning("Missing column", "Needs a `default` column.")
                    return
                var = self.p1.get()
                ct = pd.crosstab(df[var], df["default"])
                chi2, p, dof, _ = stats.chi2_contingency(ct)
                self._write(
                    [f"Chi-Square test: {var} vs default", ct.to_string(), "",
                     f"chi² = {chi2:.4f}, dof = {dof}, p-value = {p:.4e}"],
                    self._interpret(p, alpha, f"No significant association between {var} and default.",
                                    f"Significant association between {var} and default."))
            elif test == "One-Way ANOVA":
                var, grp = self.p1.get(), self.p2.get()
                groups = [g.dropna() for _, g in df.groupby(grp)[var] if len(g.dropna()) > 1]
                if len(groups) < 2:
                    messagebox.showwarning("Not enough groups", "Need at least two non-empty groups.")
                    return
                f_stat, p = stats.f_oneway(*groups)
                self._write(
                    [f"One-Way ANOVA: {var} by {grp}", f"F = {f_stat:.4f}, p-value = {p:.4e}"],
                    self._interpret(p, alpha, f"No significant difference in mean {var} across {grp} groups.",
                                    f"At least one {grp} group has a significantly different mean {var}."))
            else:
                vx, vy = self.p1.get(), self.p2.get()
                data = df[[vx, vy]].dropna()
                rho, p = stats.spearmanr(data[vx], data[vy])
                self._write(
                    [f"Spearman correlation: {vx} vs {vy}", f"Spearman ρ = {rho:.4f}, p-value = {p:.4e}"],
                    self._interpret(p, alpha, f"No significant monotonic correlation between {vx} and {vy}.",
                                    f"Significant monotonic correlation between {vx} and {vy}."))
        except Exception as exc:
            messagebox.showerror("Test failed", str(exc))


if __name__ == "__main__":
    App().mainloop()