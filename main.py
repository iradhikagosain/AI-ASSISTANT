from flask import Flask, render_template, request, jsonify
from groq import Groq
from dotenv import load_dotenv
import os

# Initialize Flask app
app = Flask(__name__)

# Load environment variables
load_dotenv()

# Get Groq API Key
api_key = os.getenv("GROQ_API_KEY")

# Initialize Groq Client
client = Groq(api_key=api_key)


@app.route("/")
def hello_world():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    try:
        question = request.form.get("question")

        if not question:
            return jsonify({"response": "Please enter a question."}), 400

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "Act like a helpful personal assistant"
                },
                {
                    "role": "user",
                    "content": question
                }
            ],
            temperature=0.7,
            max_tokens=512
        )

        answer = response.choices[0].message.content

        return jsonify({"response": answer}), 200

    except Exception as e:
        return jsonify({"response": f"Error: {str(e)}"}), 500


@app.route("/summarize", methods=["POST"])
def summarize():
    try:
        email_text = request.form.get("email")

        if not email_text:
            return jsonify({"response": "Please enter email text."}), 400

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert email assistant."
                },
                {
                    "role": "user",
                    "content": f"""
                    Summarize the following email in 2-3 concise sentences:

                    {email_text}
                    """
                }
            ],
            temperature=0.3,
            max_tokens=512
        )

        summary = response.choices[0].message.content

        return jsonify({"response": summary}), 200

    except Exception as e:
        return jsonify({"response": f"Error: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True)
