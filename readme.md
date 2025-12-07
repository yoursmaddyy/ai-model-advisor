# AI/ML Model Advisor Expert System

**Overview**
This is a rule-based Expert System designed to recommend Artificial Intelligence and Machine Learning algorithms based on user constraints. It utilizes a forward-chaining inference engine to deduce recommendations and a backward-chaining engine to explain the logic.



[Image of expert system architecture diagram]


**Features**
* **Inference Engine:** Custom Python implementation using `SymPy` for boolean logic evaluation.
* **Forward Chaining:** Derives new facts and recommendations from user inputs.
* **Backward Chaining:** Explains *why* a specific model is recommended by tracing rules.
* **Conflict Resolution:** Ranks recommendations based on rule specificity.
* **Web Interface:** Lightweight Flask GUI for interaction.

**Tech Stack**
* **Language:** Python 3.x
* **Web Framework:** Flask
* **Logic Engine:** SymPy
* **Data Storage:** JSON (Knowledge Base)

**Installation**

1.  **Clone the repository**
    ```bash
    git clone [https://github.com/yourusername/ai-model-advisor.git](https://github.com/yourusername/ai-model-advisor.git)
    cd ai-model-advisor
    ```

2.  **Install dependencies**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Verify Knowledge Base**
    Ensure `kb.json` is present in the root directory.

**Usage**

1.  **Run the application**
    ```bash
    python app_gui.py
    ```

2.  **Access the Dashboard**
    Open your browser and navigate to: `http://127.0.0.1:5000/`

3.  **Get Recommendations**
    * Select your task (Classification, Regression, etc.).
    * Define constraints (Dataset size, Interpretability, etc.).
    * Click "Get Recommendation".

**API Endpoints**

* `POST /api/query`: Returns recommendations in JSON format.
* `POST /api/backward`: Returns explanation traces for specific goals.

**Project Structure**
* `app_gui.py`: Main Flask application and inference logic.
* `kb.json`: Stores the rules (Antecedents and Consequents).

