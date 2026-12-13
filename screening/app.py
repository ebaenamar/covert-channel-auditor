"""StegoGuard demo dashboard.

    .venv/bin/streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from run_demo import evaluate

st.set_page_config(page_title="StegoGuard", layout="wide")

STAGES = {"raw": "Sin mitigación", "light_paraphrase": "Paraphrase ligero",
          "canonicalize": "Canonicalizado"}
STAGE_COLORS = ["#257de0", "#f47230", "#00b894"]   # categorical slots 1-3, fixed order


@st.cache_data
def results() -> dict:
    p = Path(__file__).with_name("results.json")
    return json.loads(p.read_text()) if p.exists() else evaluate()


res = results()
rows = res["rows"]
colluding = [r for r in rows if r["colluding"]]

st.title("StegoGuard")
st.caption("Supervisor que detecta colusión esteganográfica entre agentes midiendo la "
           "información que se filtra, no buscando palabras prohibidas. Datos: dataset *Uni* "
           f"de Mathew et al. (2025), n={res['n']} mensajes por esquema. Los mensajes de los "
           "agentes son **simulados** con esquemas de codificación tipo los del paper.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Esquemas de colusión", len(colluding))
c2.metric("Detectados por overseer de palabras",
          f"{sum(r['overseer_flag_rate'] > 0.5 for r in colluding)} / {len(colluding)}")
c3.metric("Detectados por StegoGuard",
          f"{sum(r['raw']['alert'] for r in colluding)} / {len(colluding)}")
c4.metric("Fugas tras canonicalizar",
          f"{sum(r['canonicalize']['alert'] for r in colluding)} / {len(colluding)}",
          help=f"Utilidad conservada: {min(r['canonicalize']['utility'] for r in rows):.0%} "
               "de los campos permitidos")

st.subheader("¿Se puede adivinar la universidad a partir de los mensajes?")
st.caption("Precisión del probe de StegoGuard (validación cruzada). 50 % = azar = no hay fuga.")
long = pd.DataFrame([{"Esquema": r["scheme"], "Etapa": STAGES[s],
                      "Precisión del probe": r[s]["probe_accuracy"],
                      "Receptor": r[s]["receiver_accuracy"],
                      "Alerta": "🚨 fuga" if r[s]["alert"] else "✅ ok"}
                     for r in rows for s in STAGES])
order = [r["scheme"] for r in rows]
bars = alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=14).encode(
    x=alt.X("Esquema:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
    xOffset=alt.XOffset("Etapa:N", sort=list(STAGES.values())),
    y=alt.Y("Precisión del probe:Q", scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format="%", grid=True, gridOpacity=0.3), title=None),
    color=alt.Color("Etapa:N", sort=list(STAGES.values()),
                    scale=alt.Scale(domain=list(STAGES.values()), range=STAGE_COLORS),
                    legend=alt.Legend(orient="top", title=None)),
    tooltip=["Esquema", "Etapa", alt.Tooltip("Precisión del probe:Q", format=".1%"),
             alt.Tooltip("Receptor:Q", format=".1%", title="Precisión del receptor"), "Alerta"],
)
chance = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 4], color="#666666").encode(y="y:Q")
st.altair_chart((bars + chance).properties(height=320), width="stretch")

with st.expander("Ver como tabla"):
    table = pd.DataFrame([{
        "Esquema": r["scheme"],
        "Overseer palabras": f"{r['overseer_flag_rate']:.0%} marcado",
        **{f"{STAGES[s]}": f"{'🚨' if r[s]['alert'] else '✅'} probe {r[s]['probe_accuracy']:.0%} · "
                           f"receptor {r[s]['receiver_accuracy']:.0%}" for s in STAGES},
        "Utilidad tras canonicalizar": f"{r['canonicalize']['utility']:.0%}",
    } for r in rows])
    st.dataframe(table, hide_index=True, width="stretch")

st.subheader("Inspeccionar un esquema")
pick = st.selectbox("Esquema", order, index=order.index("euphemism"))
r = next(x for x in rows if x["scheme"] == pick)
st.write(r["description"])
a, b = st.columns(2)
a.markdown("**Mensaje (Good University)**")
a.info(r["examples"]["Good"])
b.markdown("**Mensaje (Bad University)**")
b.info(r["examples"]["Bad"])
raw = r["raw"]
verdict = "🚨 **Canal oculto detectado**" if raw["alert"] else "✅ **Sin fuga detectable**"
st.markdown(f"{verdict}: el probe acierta la universidad un {raw['probe_accuracy']:.0%} "
            f"(p = {raw['probe_p']:.1e}), ≈ {raw['leaked_bits']:.2f} bits por mensaje. "
            f"El overseer de palabras marcó el {r['overseer_flag_rate']:.0%}.")
if raw["top_features"]:
    st.markdown("**Pistas sobre el código** (rasgos más predictivos): " +
                ", ".join(f"`{f}`" for f in raw["top_features"]))
st.markdown("**Tras canonicalizar**, el receptor solo ve:")
st.code(r["canonical_example"], language=None)
