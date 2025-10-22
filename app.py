# Import the tools we need
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re 

# Create our Flask web app
app = Flask(__name__)

# A helper function to calculate the score for a piece of text
def calculate_effort_score(text):
    if not text.strip():
        return 0
    
    # Split text into words using regular expressions to handle punctuation
    words = re.findall(r'\b\w+\b', text.lower())
    
    # 1. Length score: a simple count of words
    length_score = len(words)
    
    # 2. Vocabulary score: a count of unique words
    vocabulary_score = len(set(words))
    
    # Final score gives more weight to a rich vocabulary
    total_score = length_score + (vocabulary_score * 2)
    return total_score

# This is the main page of our app
@app.route('/', methods=['GET', 'POST'])
def index():
    # Store all our results in a dictionary to keep it organized
    results = {
        'text1': "",
        'text2': "",
        'name1': "Author 1",
        'name2': "Author 2",
        'similarity': None,
        'score1': None,
        'score2': None,
        'winner_name': None
    }

    # Check if the user clicked the "Calculate" button
    if request.method == 'POST':
        # Get all the data from the form
        results['text1'] = request.form.get('text1')
        results['text2'] = request.form.get('text2')
        # --- THIS IS THE FIX ---
        results['name1'] = request.form.get('name1') or "Author 1" 
        results['name2'] = request.form.get('name2') or "Author 2"
        # --- END OF FIX ---

        # Check if both text boxes have content
        if results['text1'] and results['text2']:
            # --- Similarity Calculation (same as before) ---
            documents = [results['text1'], results['text2']]
            tfidf_vectorizer = TfidfVectorizer()
            tfidf_matrix = tfidf_vectorizer.fit_transform(documents)
            similarity_score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            results['similarity'] = round(similarity_score * 100, 2)
            
            # --- Effort Score and Winner Calculation ---
            results['score1'] = calculate_effort_score(results['text1'])
            results['score2'] = calculate_effort_score(results['text2'])
            
            if results['score1'] > results['score2']:
                results['winner_name'] = results['name1']
            elif results['score2'] > results['score1']:
                results['winner_name'] = results['name2']
            else:
                results['winner_name'] = "It's a Tie!"

    # Show the webpage. Send the entire results dictionary to the HTML file.
    return render_template('index.html', results=results)

# This makes the app run when you execute the python file
if __name__ == '__main__':
    app.run(debug=True)