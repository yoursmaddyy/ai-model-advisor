#!/usr/bin/env python3
"""
app_gui.py - Flask GUI for the AI/ML Model Selection Expert System

Usage:
  1) Install dependencies:
       pip install flask sympy

  2) Run:
       python app_gui.py

  3) Open in your browser:
       http://127.0.0.1:5000/

This app reads your KB at /mnt/data/kb.json by default.
If your kb.json is in the working directory, change KB_PATH accordingly.
"""
import json
import re
from pathlib import Path
from datetime import datetime
from flask import Flask, render_template_string, request, redirect, url_for, flash, jsonify
from sympy import sympify

# Path to your KB (use your actual path)
KB_PATH = Path("kb.json")  # <--- uses the kb you uploaded
# If your kb.json sits in the current folder, use: KB_PATH = Path("kb.json")

app = Flask(__name__)

# --------- Knowledge-engine utilities (adapted from the expert_system script) ----------
def load_kb(path=KB_PATH):
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_kb(rules, path=KB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rules, f, indent=2)

def facts_to_symbols(facts: dict):
    syms = set()
    for k, v in facts.items():
        # treat boolean-like specially only if user provides True/False; KB uses categorical strings
        if isinstance(v, bool):
            if v:
                syms.add(k)
        else:
            safe_val = re.sub(r"[^0-9A-Za-z]+", "_", str(v))
            syms.add(f"{k}_{safe_val}")
    return syms

def antecedent_matches(antecedent_str: str, true_symbols: set):
    expr_txt = antecedent_str.replace(" and ", " & ").replace(" or ", " | ").replace(" not ", " ~ ")
    tokens = set(re.findall(r"\b[A-Za-z0-9_]+\b", expr_txt))
    eval_txt = expr_txt
    for tok in tokens:
        if tok in ("and", "or", "not", "True", "False"):
            continue
        val = "True" if tok in true_symbols else "False"
        eval_txt = re.sub(rf"\b{re.escape(tok)}\b", val, eval_txt)
    try:
        val = sympify(eval_txt)
        return bool(val)
    except Exception:
        return False

def forward_chain_query(kb_rules, user_facts: dict, max_iterations=50):
    true_symbols = facts_to_symbols(user_facts)
    inferred = set(true_symbols)
    fired = []
    iterations = 0
    while iterations < max_iterations:
        iterations += 1
        new_inferred = set()
        for rule in kb_rules:
            if antecedent_matches(rule['antecedent'], inferred):
                parts = [p.strip() for p in rule['consequent'].split(' or ') if p.strip()]
                for p in parts:
                    if p not in inferred and p not in new_inferred:
                        new_inferred.add(p)
                        fired.append({
                            'rule_id': rule['id'],
                            'rule_name': rule['name'],
                            'description': rule.get('description',''),
                            'inferred': p,
                            'antecedent': rule['antecedent'],
                            'consequent': rule['consequent']
                        })
        if not new_inferred:
            break
        inferred.update(new_inferred)
    recs = sorted([x for x in inferred if x.startswith('Recommend_')])
    return {'recommendations': recs, 'fired_rules': fired, 'all_facts': sorted(list(inferred))}

def apply_conflict_resolution(result):
    """
    Filters and ranks recommendations based on Rule Specificity.
    Score = 1 + number of 'and' keywords in the antecedent.
    """
    recommendation_scores = {}
    
    for rule in result['fired_rules']:
        # Calculate 'Specificity Score'
        # Example: "Task_class and Size_tiny" has 1 'and', so score = 2
        score = 1 + rule['antecedent'].count(' and ')
        
        # The inference might be a compound string like "Rec_A or Rec_B"
        # We need to split them to score each model individually
        inferred_models = [m.strip() for m in rule['inferred'].split(' or ')]
        
        for model in inferred_models:
            if not model.startswith('Recommend_'):
                continue
                
            # If we haven't seen this model, or this rule provides a stronger (more specific) justification
            if model not in recommendation_scores or score > recommendation_scores[model]['score']:
                recommendation_scores[model] = {
                    'score': score,
                    'rule_description': rule['description'],
                    'rule_name': rule['rule_name']
                }

    # Sort by score (descending)
    sorted_recs = sorted(recommendation_scores.items(), key=lambda x: x[1]['score'], reverse=True)
    
    # Return top 3 recommendations, or all if they have the same top score
    if not sorted_recs:
        return []
        
    final_recs = []
    top_score = sorted_recs[0][1]['score']
    
    for model, data in sorted_recs:
        # Strategy: Keep anything within 1 point of the top score, 
        # or hard limit to top 3
        if len(final_recs) < 3: 
            final_recs.append(model)
    
    return final_recs

# --------- Natural language explanation helpers ----------
MODEL_SUMMARIES = {
    # short pros/cons and one-line description (extend as you like)
    "DecisionTree": {
        "title": "Decision Tree",
        "one_liner": "Interpretable tree-based model that is easy to explain.",
        "pros": ["Interpretable", "Fast to train", "Handles mixed feature types"],
        "cons": ["Prone to overfitting", "Instability to small data changes"]
    },
    "LogisticRegression": {
        "title": "Logistic Regression",
        "one_liner": "Simple linear classifier; good baseline for binary/multi-class tabular tasks.",
        "pros": ["Interpretable coefficients", "Fast, low compute"],
        "cons": ["Limited for complex nonlinear patterns"]
    },
    "NaiveBayes": {
        "title": "Naive Bayes",
        "one_liner": "Simple probabilistic classifier; works well on text and small datasets.",
        "pros": ["Very fast", "Works on small data"],
        "cons": ["Strong independence assumption"]
    },
    "RandomForest": {
        "title": "Random Forest",
        "one_liner": "Ensemble of trees; strong out-of-the-box performance on tabular data.",
        "pros": ["Good accuracy", "Handles missing values", "Robust"],
        "cons": ["Less interpretable", "Higher compute than single tree"]
    },
    # fallback for many other models - will show the raw label prettified
}

def pretty_model_name(tag):
    # tag is Recommend_Whatever or Recommend_Algo_name; strip prefix and sanitize
    name = tag.replace("Recommend_", "")
    return name.replace("_", " ")

def build_nl_explanation(result: dict, user_facts: dict):
    """
    Produce a human-friendly explanation string for the output.
    """
    recs = result.get("recommendations", [])
    fired = result.get("fired_rules", [])
    lines = []
    
    if not recs:
        lines.append("No direct recommendation could be produced from the current knowledge base.")
        lines.append("Try relaxing constraints or add more rules.")
        return "\n".join(lines)

    # 1. Group fired rules by the model they inferred
    by_model = {r: [] for r in recs}
    
    # 2. Calculate specificity scores (1 point base + 1 for every 'and')
    # This helps us rank the "quality" of the reason
    rule_scores = {r['rule_id']: 1 + r['antecedent'].count(' and ') for r in fired}
    
    for fr in fired:
        inf = fr['inferred']
        if inf in by_model:
            by_model[inf].append(fr)

    # 3. Compose explanation for each recommended model
    for tag in recs:
        model = pretty_model_name(tag)
        lines.append(f"**{model}** — Suggested because:")
        
        rules_that_inferred = by_model.get(tag, [])
        
        # --- THE FIX: Sort rules by specificity score (Highest score first) ---
        rules_that_inferred.sort(key=lambda x: rule_scores.get(x['rule_id'], 0), reverse=True)
        # --------------------------------------------------------------------

        if rules_that_inferred:
            seen_desc = set()
            # We only show the top 3 most specific reasons to avoid clutter
            for rr in rules_that_inferred[:3]:  
                desc = rr.get("description") or rr.get("antecedent")
                if desc not in seen_desc:
                    lines.append(f" - {desc}")
                    seen_desc.add(desc)
        else:
            lines.append(" - The rule matched general conditions in the knowledge base.")

        # 4. Add static model summary (Pros/Cons) if available
        key = model.replace(" ", "")
        summary = MODEL_SUMMARIES.get(key)
        if summary:
            lines.append(f"  *Why this model?* {summary['one_liner']}")
            lines.append(f"  *Pros:* {', '.join(summary['pros'])}.")
            lines.append(f"  *Cons:* {', '.join(summary['cons'])}.")
        else:
            lines.append(f"  *Note:* {model} is commonly used for these characteristics.")

        lines.append("")  # Blank line for spacing

    # 5. Final generic advice based on Interpretability constraint
    need_interp = str(user_facts.get("NeedInterpretability","")).lower()
    if need_interp == "high":
        lines.append("Because you indicated high need for interpretability, prioritize simpler models (Trees, Linear) even if complex ones are listed.")
    else:
        lines.append("Since interpretability is not the main priority, you may prefer the higher-accuracy complex models (Ensembles, Deep Nets) from this list.")

    return "\n".join(lines)

def backward_chain(goal: str, kb_rules):
    """
    Returns list of rules that can derive the goal AND
    the antecedents required to achieve it.
    """
    explanations = []
    visited = set()

    def bc(target):
        if target in visited:
            return
        visited.add(target)

        for rule in kb_rules:
            consequents = [c.strip() for c in rule["consequent"].split(" or ")]
            if target in consequents:
                explanations.append({
                    "rule_id": rule["id"],
                    "rule_name": rule["name"],
                    "antecedent": rule["antecedent"],
                    "consequent": rule["consequent"],
                    "description": rule.get("description", "")
                })
                # Recursively attempt to explain each antecedent symbol
                tokens = re.findall(r"[A-Za-z0-9_]+", rule["antecedent"])
                for t in tokens:
                    # Only recurse for symbolic facts (not keywords)
                    if t.lower() not in ("and", "or", "not"):
                        bc(t)

    bc(goal)
    return explanations


# --------- Flask routes & templates ----------
INDEX_HTML = """
<!doctype html>
<html>
<head>
  <title>ML Model Advisor — Expert System</title>
  <meta charset="utf-8"/>
  <style>
    body { font-family: Inter, system-ui, sans-serif; background:#f6f8fa; color:#111; padding:24px; }
    .container { max-width:900px; margin:0 auto; background:white; padding:20px; border-radius:8px; box-shadow:0 6px 18px rgba(0,0,0,0.06);}
    h1 { margin-top:0; }
    label { display:block; margin:8px 0 4px; font-weight:600; }
    .row { display:flex; gap:12px; }
    .col { flex:1; }
    select, input[type=text], textarea { width:100%; padding:8px; border-radius:6px; border:1px solid #ddd; }
    button { background:#2563eb; color:white; border:none; padding:10px 14px; border-radius:6px; cursor:pointer; }
    .result { margin-top:18px; padding:12px; background:#f3f4f6; border-radius:6px; }
    pre { white-space:pre-wrap; }
    nav { display:flex; gap:12px; margin-bottom:14px; }
    .tab { padding:6px 10px; border-radius:6px; background:#eef2ff; cursor:pointer; }
    .admin { margin-top:12px; padding:12px; background:#fff7ed; border-radius:6px; }
    .small { font-size:0.9em; color:#555; }
  </style>
</head>
<body>
  <div class="container">
    <h1>AI/ML Model Advisor — Expert System</h1>
    <div class="small">Uses your knowledge base at: <strong>{{ kb_path }}</strong></div>

    <form method="post" action="{{ url_for('query') }}">
      <label>Task</label>
      <select name="Task">
        <option value="classification">classification</option>
        <option value="regression">regression</option>
        <option value="clustering">clustering</option>
        <option value="anomaly">anomaly</option>
      </select>

      <div class="row" style="margin-top:8px;">
        <div class="col">
          <label>Dataset Size</label>
          <select name="DatasetSize">
            <option value="tiny">tiny</option>
            <option value="small" selected>small</option>
            <option value="medium">medium</option>
            <option value="large">large</option>
          </select>
        </div>
        <div class="col">
          <label>Feature Type</label>
          <select name="FeatureType">
            <option value="tabular" selected>tabular</option>
            <option value="image">image</option>
            <option value="text">text</option>
            <option value="time_series">time_series</option>
          </select>
        </div>
      </div>

      <div class="row" style="margin-top:8px;">
        <div class="col">
          <label>Need Interpretability</label>
          <select name="NeedInterpretability">
            <option value="high" selected>high</option>
            <option value="low">low</option>
          </select>
        </div>
        <div class="col">
          <label>Compute Budget</label>
          <select name="ComputeBudget">
            <option value="low">low</option>
            <option value="medium" selected>medium</option>
            <option value="high">high</option>
          </select>
        </div>
        <div class="col">
          <label>Noisy labels?</label>
          <select name="NoisyLabels">
            <option value="no" selected>no</option>
            <option value="yes">yes</option>
          </select>
        </div>
      </div>

      <div style="margin-top:12px;">
        <button type="submit">Get Recommendation</button>
        <a href="{{ url_for('index') }}" style="margin-left:12px;">Reset</a>
      </div>
    </form>

    {% if result %}
      <div class="result">
        <h3>Recommendations</h3>
        <ul>
          {% for r in result.recommendations %}
            <li><strong>{{ r.replace('Recommend_','') }}</strong></li>
          {% endfor %}
        </ul>

        <h4>Natural-language explanation</h4>
        <pre>{{ nl_text }}</pre>

        <h4>Fired rules (raw)</h4>
        <pre>{{ result.fired_rules | tojson(indent=2) }}</pre>

        <h4>All facts (inferred)</h4>
        <pre>{{ result.all_facts | tojson(indent=2) }}</pre>
      </div>
    {% endif %}

    <div class="admin">
      <h3>Expert: Add a new rule</h3>
      <form method="post" action="{{ url_for('add_rule') }}">
        <label>Antecedent (use tokens like Task_classification and DatasetSize_small ...)</label>
        <input type="text" name="antecedent" placeholder="Task_classification and DatasetSize_small and FeatureType_tabular and NeedInterpretability_high and ComputeBudget_medium and NoisyLabels_no" required/>
        <label>Consequent (e.g. Recommend_RandomForest or Recommend_XGBoost)</label>
        <input type="text" name="consequent" placeholder="Recommend_RandomForest or Recommend_XGBoost" required/>
        <label>Description (explain the rule)</label>
        <input type="text" name="description" placeholder="Short explanation for humans"/>
        <div style="margin-top:8px;">
          <button type="submit">Add Rule</button>
        </div>
      </form>
      <div class="small" style="margin-top:8px;">
        After adding a rule, recommendations will reflect it immediately.
      </div>
    </div>

    <nav>
    <a href="{{ url_for('index') }}" class="tab">Forward Chaining</a>
    <a href="{{ url_for('backward_page') }}" class="tab">Backward Chaining</a>
    </nav>


  </div>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def index():
    return render_template_string(INDEX_HTML, kb_path=str(KB_PATH), result=None)

@app.route("/backward", methods=["GET"])
def backward_page():
    return render_template_string("""
    <html><body>
    <div class='container'>
      <h1>Backward Chaining — Explain a Model</h1>
      <form method="post" action="{{ url_for('backward_query') }}">
        <label>Goal (e.g., Recommend_RandomForest)</label>
        <input type="text" name="goal" placeholder="Recommend_RandomForest" style="width:100%; padding:8px;">
        <button type="submit" style="margin-top:10px;">Explain</button>
      </form>
    </div>
    </body></html>
    """)

@app.route("/backward", methods=["POST"])
def backward_query():
    goal = request.form.get("goal", "").strip()
    kb = load_kb()
    result = backward_chain(goal, kb)

    html = "<h2>Backward Explanation for: {}</h2>".format(goal)

    if not result:
        return html + "<p>No rules can derive this goal.</p>"

    for r in result:
        html += f"""
        <div style='background:#eef;padding:10px;margin:8px;border-radius:6px'>
            <b>Rule {r['rule_id']} — {r['rule_name']}</b><br>
            IF <code>{r['antecedent']}</code><br>
            THEN <code>{r['consequent']}</code><br>
            <i>{r['description']}</i>
        </div>
        """

    return html

@app.route("/query", methods=["POST"])
def query():
    # collect facts from form
    facts = {
        "Task": request.form.get("Task"),
        "DatasetSize": request.form.get("DatasetSize"),
        "FeatureType": request.form.get("FeatureType"),
        "NeedInterpretability": request.form.get("NeedInterpretability"),
        "ComputeBudget": request.form.get("ComputeBudget"),
        "NoisyLabels": request.form.get("NoisyLabels")
    }
    kb = load_kb()
    result = forward_chain_query(kb, facts)
    refined_recs = apply_conflict_resolution(result)
    result['recommendations'] = refined_recs 
    # --------------------------------------

    nl_text = build_nl_explanation(result, facts)
    return render_template_string(INDEX_HTML, kb_path=str(KB_PATH), result=result, nl_text=nl_text)

@app.route("/add_rule", methods=["POST"])
def add_rule():
    antecedent = request.form.get("antecedent", "").strip()
    consequent = request.form.get("consequent", "").strip()
    description = request.form.get("description", "").strip()
    if not antecedent or not consequent:
        flash("Antecedent and consequent are required", "error")
        return redirect(url_for("index"))
    kb = load_kb()
    next_id = max([r["id"] for r in kb]) + 1 if kb else 1
    new_rule = {
        "id": next_id,
        "name": f"rule_{next_id}_manual",
        "antecedent": antecedent,
        "consequent": consequent,
        "description": description,
        "created_at": datetime.utcnow().isoformat(),
        "author": "web_admin"
    }
    kb.append(new_rule)
    save_kb(kb)
    flash("Rule added", "success")
    return redirect(url_for("index"))

@app.route("/api/backward", methods=["POST"])
def api_backward():
    target = request.json.get("goal")
    kb = load_kb()
    result = backward_chain(target, kb)
    return jsonify({"goal": target, "rules": result})


@app.route("/api/query", methods=["POST"])
def api_query():
    """
    Optional JSON API for programmatic queries.
    POST JSON body: {"facts": {...}}
    """
    payload = request.json or {}
    facts = payload.get("facts", {})
    kb = load_kb()
    result = forward_chain_query(kb, facts)
    
    # --- FIX: Apply Conflict Resolution here too ---
    refined_recs = apply_conflict_resolution(result)
    result['recommendations'] = refined_recs
    # -----------------------------------------------

    nl_text = build_nl_explanation(result, facts)
    return jsonify({"result": result, "explanation": nl_text})

    
def backward_nl(goal, chain):
    lines = [f"To recommend **{goal.replace('Recommend_','')}**, the system needs:"]

    for r in chain:
        lines.append(f"- Because rule **{r['rule_name']}** says: `{r['antecedent']}` → `{r['consequent']}`")

    return "\n".join(lines)

if __name__ == "__main__":
    # ensure KB exists
    if not KB_PATH.exists():
        # attempt to create a baseline KB from the existing expert_system.py generator if available
        # but fall back to empty KB if not present.
        try:
            # try to find a local kb.json in current dir first
            local = Path("kb.json")
            if local.exists():
                save_kb(load_kb(local))
            else:
                # no local kb found - leave KB empty and warn user via terminal
                print("Warning: KB not found at", KB_PATH)
        except Exception as e:
            print("Warning: could not initialize KB:", e)
    app.run(debug=True)
