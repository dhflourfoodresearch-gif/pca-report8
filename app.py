# app.py
import re
import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression


FEATURES = ["수분", "회분", "단백질", "흡수율", "최고점도", "입도", "손상전분"]


# -----------------------------
# Utils
# -----------------------------
def to_float(x):
    s = str(x).replace(",", "").strip()
    m = re.findall(r"[-+]?\d*\.?\d+", s)
    return float(m[0]) if m else np.nan


def parse_paste(text: str) -> pd.DataFrame:
    raw = (text or "").strip()
    if not raw:
        return pd.DataFrame()
    sep = "\t" if "\t" in raw else ","
    df = pd.read_csv(io.StringIO(raw), sep=sep, engine="python")
    df.columns = df.columns.astype(str).str.strip()
    return df


def guess_name_col(df: pd.DataFrame) -> str:
    for cand in ["이름", "제품명", "name", "sample", "샘플", "시료"]:
        if cand in df.columns:
            return cand
    return df.columns[0]


def clean_series(s: pd.Series) -> pd.Series:
    return s.astype(str).replace({"nan": ""}).fillna("").str.strip()


def quadrant(pc1, pc2):
    if pc1 >= 0 and pc2 >= 0:
        return "Q1(+,+)"
    if pc1 < 0 and pc2 >= 0:
        return "Q2(-,+)"
    if pc1 < 0 and pc2 < 0:
        return "Q3(-,-)"
    return "Q4(+,-)"


def axis_description_from_loadings(pca_model: PCA):
    load = pd.DataFrame(
        pca_model.components_.T,
        index=FEATURES,
        columns=["PC1_loading", "PC2_loading"]
    )

    def fmt_top(col):
        s = load[col]
        pos = s.sort_values(ascending=False).head(3)
        neg = s.sort_values(ascending=True).head(3)
        pos_txt = ", ".join([f"{k}(+{v:.2f})" for k, v in pos.items()])
        neg_txt = ", ".join([f"{k}({v:.2f})" for k, v in neg.items()])
        return pos_txt, neg_txt

    pc1_pos, pc1_neg = fmt_top("PC1_loading")
    pc2_pos, pc2_neg = fmt_top("PC2_loading")

    pc1_txt = f"PC1: {pc1_pos} ↑ / {pc1_neg} ↓"
    pc2_txt = f"PC2: {pc2_pos} ↑ / {pc2_neg} ↓"
    return pc1_txt, pc2_txt, load


def zscore_by_group(df: pd.DataFrame, group_col: str):
    global_mean = df[FEATURES].mean()
    global_std = df[FEATURES].std(ddof=0).replace(0, 1e-9)

    out = {}
    for g in df[group_col].unique():
        gdf = df[df[group_col] == g]
        z = (gdf[FEATURES].mean() - global_mean) / global_std
        out[g] = z
    return out


def _make_color_map(keys):
    palette = [
        "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        "#aec7e8", "#ff9896", "#98df8a", "#c5b0d5", "#ffbb78",
        "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5"
    ]
    keys = list(dict.fromkeys(keys))
    return {k: palette[i % len(palette)] for i, k in enumerate(keys)}


def _parse_cluster_code(code: str):
    # "3-2" -> (3,2)
    try:
        a, b = str(code).split("-")
        return int(a), int(b)
    except Exception:
        return (10**9, 10**9)


def plot_pca_main(df: pd.DataFrame, name_col: str):
    """대군집 플랏: 색 = 대군집(군집)"""
    keys = sorted(df["군집"].unique())
    colors = _make_color_map(keys)

    fig = go.Figure()
    for g in keys:
        d = df[df["군집"] == g]
        fig.add_trace(go.Scatter(
            x=d["PC1"], y=d["PC2"],
            mode="markers+text",
            text=d[name_col],
            textposition="top center",
            marker=dict(size=14, color=colors.get(g, "black"), symbol="diamond"),
            name=f"대군집 {g}"
        ))

    fig.update_layout(
        height=650,
        plot_bgcolor="white",
        title="PCA Plot (대군집 색상 구분)",
        xaxis=dict(title="PC1", zeroline=True, zerolinewidth=2, zerolinecolor="black",
                   showgrid=True, gridcolor="rgba(0,0,0,0.12)"),
        yaxis=dict(title="PC2", zeroline=True, zerolinewidth=2, zerolinecolor="black",
                   showgrid=True, gridcolor="rgba(0,0,0,0.12)"),
        legend_title="대군집"
    )
    return fig


def plot_pca_sub(df: pd.DataFrame, name_col: str):
    """소군집 플랏: 색 = 군집코드(대-소)"""
    keys = sorted(df["군집코드"].unique(), key=_parse_cluster_code)
    colors = _make_color_map(keys)

    fig = go.Figure()
    for code in keys:
        d = df[df["군집코드"] == code]
        fig.add_trace(go.Scatter(
            x=d["PC1"], y=d["PC2"],
            mode="markers+text",
            text=d[name_col],
            textposition="top center",
            marker=dict(size=14, color=colors.get(code, "black"), symbol="diamond"),
            name=f"{code}"
        ))

    fig.update_layout(
        height=650,
        plot_bgcolor="white",
        title="PCA Plot (소군집: 군집코드(대-소) 색상 구분)",
        xaxis=dict(title="PC1", zeroline=True, zerolinewidth=2, zerolinecolor="black",
                   showgrid=True, gridcolor="rgba(0,0,0,0.12)"),
        # ✅ 중복 키워드 제거 완료
        yaxis=dict(title="PC2", zeroline=True, zerolinewidth=2, zerolinecolor="black",
                   showgrid=True, gridcolor="rgba(0,0,0,0.12)"),
        legend_title="군집코드"
    )
    return fig


def softmax_math_block():
    return r"""
\[
z_k = b_k + \sum_{j=1}^{7} w_{k,j} x_j
\]
\[
P(y=k|x)=\frac{e^{z_k}}{\sum_{c=1}^{K} e^{z_c}}
\]
\[
\sum_{k=1}^{K} P(y=k|x)=1
\]
(\(x\): Z-score 표준화된 7개 변수)
"""


def softmax_formula_block(classes, coef_df, intercept_s):
    """
    클래스명이 한글/슬래시 포함 시 LaTeX 깨짐 방지:
    - z_1, z_2 ... 표기
    - 클래스 매핑표 제공
    """
    mapping_lines = "\n".join([rf"\[{i+1}\rightarrow \text{{{cls}}}\]" for i, cls in enumerate(classes)])
    base = softmax_math_block()

    exp_lines = []
    for i, cls in enumerate(classes):
        terms = []
        for j, feat in enumerate(FEATURES, start=1):
            w = float(coef_df.loc[cls, feat])
            sign = "+" if w >= 0 else "-"
            terms.append(rf"{sign}\,{abs(w):.4f}x_{{{j}}}")
        b = float(intercept_s.loc[cls])
        b_sign = "+" if b >= 0 else "-"
        expr = " ".join(terms).lstrip("+").strip()
        exp_lines.append(rf"\[ z_{{{i+1}}} = {expr}\ {b_sign}\ {abs(b):.4f} \]")

    xmap = r",\ ".join([rf"x_{{{i}}}=\text{{{FEATURES[i-1]}}}" for i in range(1, 8)])
    tail = rf"\[ ({xmap})\quad (\text{{모두 Z-score 표준화 값}}) \]"

    return base + "\n".join(exp_lines) + "\n" + tail + "\n" + r"\[\text{클래스 매핑}\]" + "\n" + mapping_lines


def compute_z_and_proba_for_one(xz_row: np.ndarray, classes, coef, intercept):
    z = intercept + coef @ xz_row
    zmax = np.max(z)
    e = np.exp(z - zmax)
    p = e / np.sum(e)
    return (
        pd.Series(z, index=classes, name="z_k"),
        pd.Series(p, index=classes, name="P(y=k|x)")
    )


# -----------------------------
# App
# -----------------------------
st.set_page_config(page_title="PCA(대/소군집)+Softmax", layout="wide")
tab1, tab2 = st.tabs(["PCA 기반 품질 분류(대/소)", "Softmax 용도 예측(수식/검증 포함)"])


# =================================================
# TAB 1
# =================================================
with tab1:
    st.header("PCA 기반 강력분 품질 분류 (대군집 + 군집 내 PCA 기반 소군집)")

    st.info("필수: 이름(또는 제품명) + 7변수. '용도' 열이 있으면 정답 라벨로 사용(선택).")
    raw_text = st.text_area("Raw 데이터 붙여넣기", height=240, key="raw_train")

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        k_main = st.slider("대군집 수(K_main)", 2, 8, 3, key="k_main")
    with c2:
        k_sub = st.slider("소군집 수(K_sub, 각 대군집 내부)", 2, 6, 3, key="k_sub")
    with c3:
        st.caption("소군집: 각 대군집 내부에서 표준화 변수(Xz_g)로 PCA(2D) 후 K-means(K_sub) 분할. "
                   "플랏은 '대군집용 1개' + '소군집용 1개'를 연달아 출력합니다.")

    if not raw_text.strip():
        st.stop()

    df0 = parse_paste(raw_text)
    if df0.empty:
        st.error("붙여넣기 데이터를 읽지 못했습니다.")
        st.stop()

    name_col = guess_name_col(df0)
    missing = [c for c in FEATURES if c not in df0.columns]
    if missing:
        st.error(f"필수 컬럼이 없습니다: {missing}")
        st.stop()

    df = df0.copy()
    df["이름"] = df[name_col].astype(str).str.strip()

    if "용도" in df.columns:
        df["용도"] = clean_series(df["용도"])
    else:
        df["용도"] = ""

    # 숫자 변환 + 결측 평균 대체
    for c in FEATURES:
        df[c] = df[c].apply(to_float)
        df[c] = df[c].fillna(df[c].mean())

    # 표준화 + 전체 PCA
    scaler = StandardScaler()
    Xz = scaler.fit_transform(df[FEATURES].to_numpy())

    pca = PCA(n_components=2, random_state=0)
    PC = pca.fit_transform(Xz)
    df["PC1"] = PC[:, 0]
    df["PC2"] = PC[:, 1]
    evr = pca.explained_variance_ratio_
    evr_pc1, evr_pc2 = float(evr[0]), float(evr[1])

    # 대군집: 전체 PCA score 공간에서
    km_main = KMeans(n_clusters=k_main, random_state=0, n_init="auto")
    df["군집"] = (km_main.fit_predict(PC) + 1).astype(int)

    # 소군집: 각 대군집 내부에서 PCA -> KMeans
    sub_labels = np.ones(len(df), dtype=int)
    sub_pca_info = {}

    for g in sorted(df["군집"].unique()):
        idx = df.index[df["군집"] == g].to_numpy()

        if len(idx) < k_sub:
            sub_labels[idx] = 1
            sub_pca_info[g] = {"note": f"표본수({len(idx)}) < K_sub({k_sub}) → 소군집 미분할(1로 처리)"}
            continue

        Xz_g = Xz[idx]
        pca_g = PCA(n_components=2, random_state=0)
        PC_g = pca_g.fit_transform(Xz_g)

        km_sub = KMeans(n_clusters=k_sub, random_state=0, n_init="auto")
        sub = km_sub.fit_predict(PC_g) + 1
        sub_labels[idx] = sub.astype(int)

        sub_pca_info[g] = {
            "evr": pca_g.explained_variance_ratio_,
            "loadings": pd.DataFrame(
                pca_g.components_.T,
                index=FEATURES,
                columns=["PC1_loading", "PC2_loading"]
            )
        }

    df["소군집"] = sub_labels.astype(int)
    df["군집코드"] = df["군집"].astype(str) + "-" + df["소군집"].astype(str)

    # ---- Plot 2개 연달아 ----
    st.subheader("1) PCA Plot (대군집)")
    st.plotly_chart(plot_pca_main(df, "이름"), use_container_width=True)

    st.subheader("2) PCA Plot (소군집: 군집코드)")
    st.plotly_chart(plot_pca_sub(df, "이름"), use_container_width=True)

    # 축 해석 + 분산비율
    st.subheader("3) 전체 PCA 축 해석 및 설명분산비율")
    st.write(f"Explained variance ratio: PC1={evr_pc1:.3f}, PC2={evr_pc2:.3f}, 합계={evr_pc1+evr_pc2:.3f}")

    pc1_txt, pc2_txt, load_df = axis_description_from_loadings(pca)
    st.write(pc1_txt)
    st.write(pc2_txt)
    with st.expander("전체 PCA Loading(변수 기여도)"):
        st.dataframe(load_df, use_container_width=True)

    with st.expander("대군집 내부 PCA(소군집 분할용) 결과"):
        st.caption("각 대군집 내부 표준화 데이터(Xz_g)로 PCA(2D) 후 K-means(K_sub) 분할 결과입니다.")
        for g in sorted(df["군집"].unique()):
            st.markdown(f"**대군집 {g}**")
            info = sub_pca_info.get(g, {})
            if "note" in info:
                st.write(info["note"])
                continue
            evr_g = info["evr"]
            st.write(f"- 내부 PCA EVR: PC1={float(evr_g[0]):.3f}, PC2={float(evr_g[1]):.3f}, 합계={float(evr_g[0]+evr_g[1]):.3f}")
            st.dataframe(info["loadings"], use_container_width=True)

    # -----------------------------
    # 소군집(군집코드)별 특성/해석 + 용도 지정
    # -----------------------------
    st.subheader("4) 군집(소군집: 군집코드)별 특성/해석(표) + 용도 지정")

    z_map_code = zscore_by_group(df, "군집코드")

    labeled = df[df["용도"].str.strip().ne("")]
    mode_map_code = {}
    for code in sorted(df["군집코드"].unique(), key=_parse_cluster_code):
        s = labeled[labeled["군집코드"] == code]["용도"]
        mode_map_code[code] = s.value_counts().idxmax() if len(s) > 0 else ""

    usage_options = [
        "",
        "식빵/풀먼",
        "산형식빵/일반빵",
        "바게트/하드",
        "피자/포카치아",
        "페이스트리/크루아상",
        "과자빵/단과자",
        "기타"
    ]
    st.caption("※ 이제 '대군집'이 아니라 **소군집(군집코드)** 단위로 용도를 지정합니다. (탭2 학습에 사용 가능)")

    # 군집코드별 selectbox (대군집별 묶음)
    codes_sorted = sorted(df["군집코드"].unique(), key=_parse_cluster_code)
    code_to_usage = {}

    groups = {}
    for code in codes_sorted:
        main = int(str(code).split("-")[0]) if "-" in str(code) else 0
        groups.setdefault(main, []).append(code)

    for main in sorted(groups.keys()):
        st.markdown(f"**대군집 {main}의 소군집 용도 지정**")
        cols = st.columns(min(3, len(groups[main])))
        for i, code in enumerate(groups[main]):
            with cols[i % len(cols)]:
                default_val = mode_map_code.get(code, "")
                if default_val not in usage_options:
                    default_val = ""
                code_to_usage[code] = st.selectbox(
                    f"군집코드 {code}",
                    usage_options,
                    index=usage_options.index(default_val),
                    key=f"usage_code_{code}"
                )

    df["군집코드_지정용도"] = df["군집코드"].map(code_to_usage)

    rows = []
    for code in codes_sorted:
        gdf = df[df["군집코드"] == code]
        cx, cy = gdf["PC1"].mean(), gdf["PC2"].mean()

        z = z_map_code[code]
        top_pos = z.sort_values(ascending=False).head(3)
        top_neg = z.sort_values(ascending=True).head(3)

        rows.append({
            "군집코드": code,
            "표본수": len(gdf),
            "중심(PC1)": round(float(cx), 3),
            "중심(PC2)": round(float(cy), 3),
            "사분면": quadrant(cx, cy),
            "높은 특성 Top3(z)": ", ".join([f"{k}({v:+.2f})" for k, v in top_pos.items()]),
            "낮은 특성 Top3(z)": ", ".join([f"{k}({v:+.2f})" for k, v in top_neg.items()]),
            "라벨 최빈(용도)": mode_map_code.get(code, ""),
            "군집코드 지정 용도": code_to_usage.get(code, ""),
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    if st.button("저장/적용 (탭2에서 사용)"):
        st.session_state["trained_df"] = df.copy()
        st.session_state["trained_scaler"] = scaler
        st.success("저장 완료. 탭 2로 이동하세요.")

    st.subheader("5) 결과 테이블 (대군집/소군집 포함)")
    st.dataframe(df, use_container_width=True)


# =================================================
# TAB 2
# =================================================
with tab2:
    st.header("Softmax 용도 예측 (선형식/확률식/확률합=1 + 단일 제품 검증)")

    if "trained_df" not in st.session_state or "trained_scaler" not in st.session_state:
        st.warning("탭 1에서 군집 용도 지정 후 [저장/적용] 버튼을 눌러주세요.")
        st.stop()

    df_train = st.session_state["trained_df"].copy()
    scaler = st.session_state["trained_scaler"]

    if "용도" not in df_train.columns:
        df_train["용도"] = ""
    if "군집코드_지정용도" not in df_train.columns:
        df_train["군집코드_지정용도"] = ""

    label_mode = st.radio(
        "학습 라벨 선택",
        ["용도(정답 라벨)", "군집코드_지정용도(사용자 지정: 소군집 기준)"],
        horizontal=True
    )

    if label_mode.startswith("용도"):
        y = clean_series(df_train["용도"])
        label_name = "용도(정답 라벨)"
    else:
        y = clean_series(df_train["군집코드_지정용도"])
        label_name = "군집코드_지정용도(사용자 지정: 소군집 기준)"

    train_mask = y.ne("")
    if train_mask.sum() < 6 or y[train_mask].nunique() < 2:
        st.warning("학습 라벨이 부족합니다. (라벨 있는 행 ≥ 6, 라벨 종류 ≥ 2 필요)")
        st.stop()

    X_train = scaler.transform(df_train[FEATURES].to_numpy())

    clf = LogisticRegression(solver="lbfgs", max_iter=3000)
    clf.fit(X_train[train_mask.values], y[train_mask.values])

    st.success(f"Softmax 학습 완료 (라벨: {label_name})")

    st.subheader("1) 계수표(회귀계수/절편)")
    coef_tbl = pd.DataFrame(clf.coef_, columns=FEATURES, index=clf.classes_)
    intercept_s = pd.Series(clf.intercept_, index=clf.classes_, name="절편(b)")
    show_tbl = coef_tbl.copy()
    show_tbl["절편(b)"] = intercept_s
    st.dataframe(show_tbl, use_container_width=True)

    st.subheader("2) 선형식(z_k) + 확률식(Softmax) + 확률합=1")
    with st.expander("수식 펼치기(논문용 표기)", expanded=True):
        st.markdown(softmax_formula_block(clf.classes_, coef_tbl, intercept_s))

    st.subheader("3) 새 Raw 데이터 입력 → 용도 확률 예측")
    st.info("탭1과 동일한 7변수 형식으로 붙여넣기(이름 열 포함 권장).")

    raw_pred = st.text_area("예측용 Raw 붙여넣기", height=200, key="raw_pred")
    if not raw_pred.strip():
        st.stop()

    dfp0 = parse_paste(raw_pred)
    if dfp0.empty:
        st.error("붙여넣기 데이터를 읽지 못했습니다.")
        st.stop()

    name_col = guess_name_col(dfp0)
    missing = [c for c in FEATURES if c not in dfp0.columns]
    if missing:
        st.error(f"필수 컬럼이 없습니다: {missing}")
        st.stop()

    dfp = dfp0.copy()
    dfp["이름"] = dfp[name_col].astype(str).str.strip()
    for c in FEATURES:
        dfp[c] = dfp[c].apply(to_float)

    if dfp[FEATURES].isna().any().any():
        st.warning("예측 데이터에 빈칸/비숫자가 있어 평균으로 대체했습니다.")
        for c in FEATURES:
            dfp[c] = dfp[c].fillna(dfp[c].mean())

    X_pred = scaler.transform(dfp[FEATURES].to_numpy())
    proba = clf.predict_proba(X_pred)
    pred = clf.predict(X_pred)

    out = dfp[["이름"]].copy()
    for i, cls in enumerate(clf.classes_):
        out[f"P({cls})"] = np.round(proba[:, i], 4)
    out["예측용도"] = pred
    out["최대확률"] = np.round(np.max(proba, axis=1), 4)
    out["확률합(검증)"] = np.round(np.sum(proba, axis=1), 6)
    st.dataframe(out, use_container_width=True)

    st.subheader("4) 단일 제품 1개 선택 → z_k / 확률 / 확률합=1 검증")
    pick = st.selectbox("제품(이름) 선택", out["이름"].tolist())
    pick_idx = out.index[out["이름"] == pick][0]

    z_s, p_s = compute_z_and_proba_for_one(
        xz_row=X_pred[pick_idx],
        classes=clf.classes_,
        coef=clf.coef_,
        intercept=clf.intercept_
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(r"**선형 예측값 \(z_k\)**")
        st.dataframe(z_s.to_frame(), use_container_width=True)
    with c2:
        st.markdown(r"**확률 \(P(y=k|x)\)**")
        st.dataframe(p_s.to_frame(), use_container_width=True)

    st.markdown(rf"**확률 합(검증)**  \(\sum_k P(y=k|x)\) = **{float(p_s.sum()):.6f}**  (이론적으로 1)")
