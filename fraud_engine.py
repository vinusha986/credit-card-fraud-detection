import json
import joblib
import numpy as np
import pandas as pd
import shap

from pathlib import Path
import database


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fraud_model.joblib"
INFO_PATH = BASE_DIR / "models" / "model_info.json"


class FraudDetectionEngine:

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Trained model not found. Run train_model.py first.")

        self.model = joblib.load(MODEL_PATH)

        with open(INFO_PATH, "r", encoding="utf-8") as file:
            self.model_info = json.load(file)

        self.features = self.model_info["features"]
        self.threshold = float(self.model_info.get("threshold", 0.5))
        self.model_name = self.model_info.get("model_name", "Random Forest")

        self.explainer = None
        self.explainer_error = None

        database.initialize_database()

    def set_threshold(self, threshold):
        if not 0 < threshold < 1:
            raise ValueError("Threshold must be between 0 and 1.")
        self.threshold = float(threshold)

    def reset_threshold(self):
        self.threshold = float(self.model_info.get("threshold", 0.5))

    def validate_transaction(self, transaction):
        missing = [f for f in self.features if f not in transaction]

        if missing:
            raise ValueError(f"Missing features: {missing}")

        values = {}

        for feature in self.features:
            try:
                value = float(transaction[feature])
            except (TypeError, ValueError):
                raise ValueError(f"Invalid numeric value for {feature}")

            if not np.isfinite(value):
                raise ValueError(f"{feature} must be a finite number.")

            values[feature] = value

        if values.get("Amount", 0) < 0:
            raise ValueError("Amount cannot be negative.")

        if values.get("Time", 0) < 0:
            raise ValueError("Time cannot be negative.")

        return values

    def _prepare_input(self, transaction):
        values = self.validate_transaction(transaction)
        return pd.DataFrame([values], columns=self.features)

    def predict(self, transaction, save=True):
        input_df = self._prepare_input(transaction)

        probability = float(self.model.predict_proba(input_df)[0][1])
        prediction = int(probability >= self.threshold)

        if probability < 0.30:
            risk_level = "Low"
        elif probability < 0.70:
            risk_level = "Medium"
        else:
            risk_level = "High"

        transaction_ref = (
            "TXN-" + pd.Timestamp.now().strftime("%Y%m%d%H%M%S%f")
        )

        database_id = None

        if save:
            database_id = database.save_transaction(
                transaction_ref=transaction_ref,
                transaction_time=input_df.iloc[0]["Time"],
                amount=input_df.iloc[0]["Amount"],
                prediction=prediction,
                risk_score=probability * 100,
                model_name=self.model_name,
                input_data=json.dumps(input_df.iloc[0].to_dict())
            )

        return {
            "transaction_ref": transaction_ref,
            "prediction": prediction,
            "prediction_label": "Fraud" if prediction == 1 else "Genuine",
            "risk_score": round(probability * 100, 2),
            "risk_level": risk_level,
            "threshold": self.threshold,
            "model_name": self.model_name,
            "amount": float(input_df.iloc[0]["Amount"]),
            "transaction_time": float(input_df.iloc[0]["Time"]),
            "timestamp": pd.Timestamp.now().isoformat(),
            "database_id": database_id
        }

    def _get_explainer(self):
        if self.explainer is not None:
            return self.explainer

        if self.explainer_error:
            raise RuntimeError(self.explainer_error)

        try:
            if hasattr(self.model, "named_steps"):
                steps = list(self.model.named_steps.values())
                estimator = steps[-1]
            else:
                estimator = self.model

            self.explainer = shap.TreeExplainer(estimator)
            return self.explainer

        except Exception as error:
            self.explainer_error = str(error)
            raise RuntimeError(
                "SHAP explainer could not be initialized: " + str(error)
            )

    def explain_prediction(self, transaction, top_n=15):
        input_df = self._prepare_input(transaction)

        try:
            explainer = self._get_explainer()

            if hasattr(self.model, "named_steps"):
                steps = list(self.model.named_steps.values())
                transformer_steps = steps[:-1]

                transformed = input_df

                for transformer in transformer_steps:
                    transformed = transformer.transform(transformed)

                if hasattr(transformed, "toarray"):
                    transformed = transformed.toarray()

                transformed = np.asarray(transformed)
            else:
                transformed = input_df.to_numpy()

            shap_values = explainer.shap_values(transformed)

            if isinstance(shap_values, list):
                values = np.asarray(shap_values[-1])[0]
            else:
                values = np.asarray(shap_values)

                if values.ndim == 3:
                    values = values[0, :, -1]
                elif values.ndim == 2:
                    values = values[0]

            feature_names = self.features

            if len(feature_names) != len(values):
                feature_names = [
                    f"Feature {i + 1}" for i in range(len(values))
                ]

            explain_df = pd.DataFrame({
                "Feature": feature_names,
                "SHAP impact": values
            })

            explain_df["Absolute impact"] = explain_df["SHAP impact"].abs()

            explain_df = explain_df.sort_values(
                "Absolute impact",
                ascending=False
            ).head(top_n)

            explain_df["Direction"] = np.where(
                explain_df["SHAP impact"] >= 0,
                "Increases fraud prediction",
                "Decreases fraud prediction"
            )

            return {
                "success": True,
                "explanation": explain_df.reset_index(drop=True),
                "base_value": str(explainer.expected_value),
                "message": "SHAP explanation generated successfully."
            }

        except Exception as error:
            return {
                "success": False,
                "explanation": pd.DataFrame(),
                "base_value": None,
                "message": str(error)
            }

    def create_investigation_case(
        self,
        transaction_id,
        priority="Medium",
        assigned_to="Analyst",
        notes=""
    ):
        return database.create_case(
            transaction_id=transaction_id,
            priority=priority,
            assigned_to=assigned_to,
            notes=notes
        )
    def _get_explainer(self):
        if self.explainer is not None:
            return self.explainer

        if hasattr(self.model, "named_steps"):
            estimator = list(self.model.named_steps.values())[-1]
        else:
            estimator = self.model

        self.explainer = shap.TreeExplainer(estimator)
        return self.explainer

    def explain_prediction(self, transaction, top_n=15):
        try:
            input_df = self._prepare_input(transaction)
            explainer = self._get_explainer()

            if hasattr(self.model, "named_steps"):
                steps = list(self.model.named_steps.values())
                transformed = input_df

                for transformer in steps[:-1]:
                    transformed = transformer.transform(transformed)

                if hasattr(transformed, "toarray"):
                    transformed = transformed.toarray()
                transformed = np.asarray(transformed)
            else:
                transformed = input_df.to_numpy()

            shap_values = explainer.shap_values(transformed)

            if isinstance(shap_values, list):
                values = np.asarray(shap_values[-1])[0]
            else:
                values = np.asarray(shap_values)
                if values.ndim == 3:
                    values = values[0, :, -1]
                elif values.ndim == 2:
                    values = values[0]

            names = self.features

            if len(names) != len(values):
                names = [f"Feature {i+1}" for i in range(len(values))]

            explain_df = pd.DataFrame({
                "Feature": names,
                "SHAP impact": values
            })

            explain_df["Absolute impact"] = (
                explain_df["SHAP impact"].abs()
            )

            explain_df = explain_df.sort_values(
                "Absolute impact",
                ascending=False
            ).head(top_n)

            explain_df["Direction"] = np.where(
                explain_df["SHAP impact"] >= 0,
                "Increases fraud prediction",
                "Decreases fraud prediction"
            )

            return {
                "success": True,
                "explanation": explain_df.reset_index(drop=True),
                "base_value": str(explainer.expected_value),
                "message": "SHAP explanation generated successfully."
            }

        except Exception as error:
            return {
                "success": False,
                "explanation": pd.DataFrame(),
                "base_value": None,
                "message": str(error)
            }