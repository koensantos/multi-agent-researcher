from flask import Flask
from llm import get_completion, combined_response
# Initialize the Flask application instance
app = Flask(__name__)

# Define a route for the home page
@app.route("/")
def home():
    return combined_response("Who is the current president of the United States?")

# Run the app locally if executed directly
if __name__ == "__main__":
    app.run(debug=True)