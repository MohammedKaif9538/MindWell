from flask import Flask, json,redirect,render_template,flash,request, jsonify, abort
from flask.globals import request, session
from flask.helpers import url_for
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash,check_password_hash

from flask_login import login_required,logout_user,login_user,login_manager,LoginManager,current_user

#from flask_mail import Mail


import json
import os
import random
import numpy as np
import pickle
import pandas as pd
import json
import plotly
import plotly.express as px
import plotly.graph_objs as go

from sentence_transformers import SentenceTransformer, util
from transformers import logging as hf_logging



hf_logging.set_verbosity_error()

model = pickle.load(open('stresslevel.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
#creation of the Flask Application named as "app"
# mydatabase connection
local_server=True



app = Flask(__name__,
            static_url_path='', 
            static_folder='static',
            template_folder='templates')

CHATBOT_DEFAULT_RESPONSE = (
    "I'm here to help. Could you rephrase that or share a bit more detail?"
)
CRISIS_RESPONSE = (
    "I'm really sorry you're feeling this way. You deserve support. "
    "If you're in immediate danger, contact your local emergency number. "
    "You can also reach a helpline: 080 2572 2573 or +91 901 9708133."
)
CRISIS_KEYWORDS = {
    "suicide", "self harm", "self-harm", "kill myself", "end my life", "die",
    "hurt myself", "no reason to live"
}

def _load_chatbot_intents():
    intents_path = os.path.join(app.root_path, "chatbot_intents.json")
    if not os.path.exists(intents_path):
        return []
    with open(intents_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("intents", [])


def _build_chatbot_model():
    intents = _load_chatbot_intents()
    patterns = []
    tags = []
    responses_by_tag = {}

    for intent in intents:
        tag = intent.get("tag")
        patterns_list = intent.get("patterns", [])
        responses = intent.get("responses", [])
        if not tag or not patterns_list or not responses:
            continue
        responses_by_tag[tag] = responses
        for pattern in patterns_list:
            patterns.append(pattern)
            tags.append(tag)

    if not patterns:
        return None, None, None

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    pattern_embeddings = model.encode(patterns, normalize_embeddings=True)
    return model, pattern_embeddings, {"tags": tags, "responses": responses_by_tag}


CHATBOT_MODEL, CHATBOT_PATTERN_EMBEDDINGS, CHATBOT_META = _build_chatbot_model()


def get_chatbot_response(message: str) -> str:
    if not message:
        return CHATBOT_DEFAULT_RESPONSE

    message_lower = message.lower()
    if any(keyword in message_lower for keyword in CRISIS_KEYWORDS):
        return CRISIS_RESPONSE

    if not CHATBOT_MODEL or CHATBOT_PATTERN_EMBEDDINGS is None or not CHATBOT_META:
        return CHATBOT_DEFAULT_RESPONSE

    message_embedding = CHATBOT_MODEL.encode([message], normalize_embeddings=True)
    similarities = util.cos_sim(message_embedding, CHATBOT_PATTERN_EMBEDDINGS).flatten().cpu().numpy()
    best_index = int(similarities.argmax())
    best_score = float(similarities[best_index])

    if best_score < 0.35:
        return CHATBOT_DEFAULT_RESPONSE

    tag = CHATBOT_META["tags"][best_index]
    responses = CHATBOT_META["responses"].get(tag, [])
    if not responses:
        return CHATBOT_DEFAULT_RESPONSE

    return random.choice(responses)

# app.config['SQLALCHEMY_DATABASE_URI']='mysql://root:@localhost/mental'

app.config['SQLALCHEMY_DATABASE_URI']='sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS']=False

db=SQLAlchemy(app)
app.secret_key="tandrima"
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

class User(db.Model, UserMixin):
    id=db.Column(db.Integer,primary_key=True)
    usn=db.Column(db.String(20),unique=True)
    pas=db.Column(db.String(1000))
    role=db.Column(db.String(20), nullable=False, default="user")
    health_data = db.relationship("HealthData", backref="user", lazy=True)
    stress_predictions = db.relationship("StressPrediction", backref="user", lazy=True)
    dashboard_history = db.relationship("DashboardHistory", backref="user", lazy=True)
    therapy_sessions = db.relationship("TherapySession", backref="user", lazy=True)
    chatbot_logs = db.relationship("ChatbotLog", backref="user", lazy=True)
    admin_actions = db.relationship("AdminAction", backref="user", lazy=True)

class HealthData(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    sleeping_hours = db.Column(db.Float, nullable=False)
    blood_pressure = db.Column(db.Float, nullable=False)
    respiration_rate = db.Column(db.Float, nullable=False)
    heart_rate = db.Column(db.Float, nullable=False)
    recorded_at = db.Column(db.DateTime, nullable=False, default=db.func.now())

class StressPrediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    health_data_id = db.Column(db.Integer, db.ForeignKey('health_data.id'))
    stress_label = db.Column(db.String(50), nullable=False)
    stress_score = db.Column(db.Float)
    model_version = db.Column(db.String(50))
    predicted_at = db.Column(db.DateTime, nullable=False, default=db.func.now())

class DashboardHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    summary = db.Column(db.Text)
    chart_refs = db.Column(db.Text)
    created_at = db.Column(db.DateTime, nullable=False, default=db.func.now())

class TherapySession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    session_type = db.Column(db.String(30), nullable=False)
    session_name = db.Column(db.String(100))
    duration_minutes = db.Column(db.Integer)
    notes = db.Column(db.Text)
    started_at = db.Column(db.DateTime)
    ended_at = db.Column(db.DateTime)

class ChatbotLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    user_message = db.Column(db.Text, nullable=False)
    bot_reply = db.Column(db.Text, nullable=False)
    intent = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    sent_at = db.Column(db.DateTime, nullable=False, default=db.func.now())

class AdminAction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    action = db.Column(db.String(50), nullable=False)
    target_type = db.Column(db.String(50))
    target_id = db.Column(db.Integer)
    action_at = db.Column(db.DateTime, nullable=False, default=db.func.now())

# Create database tables
with app.app_context():
    db.create_all()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/signup')
@app.route('/signup',methods=['POST','GET'])
def signup():
    if request.method=="POST":
        usn=request.form.get('usn')
        pas=request.form.get('pas')
        
        # print(usn,pas)
        encpassword=generate_password_hash(pas)
        user=User.query.filter_by(usn=usn).first()
        if user:
            flash("UserID is already taken","warning")
            return render_template("usersignup.html")
        
        # Create new user using ORM instead of raw SQL
        role = "admin" if usn.lower() == "admin" else "user"
        new_user = User(usn=usn, pas=encpassword, role=role)
        db.session.add(new_user)
        db.session.commit()
                
        flash("SignUp Success Please Login","success")
        return render_template("userlogin.html")        

    return render_template("usersignup.html")

@app.route('/login',methods=['POST','GET'])
def login():
    if request.method=="POST":
        usn=request.form.get('usn')
        pas=request.form.get('pas')
        user=User.query.filter_by(usn=usn).first()
        if user and check_password_hash(user.pas,pas):
            if user.role != "admin" and user.usn.lower() == "admin":
                user.role = "admin"
                db.session.commit()
            login_user(user)
            return redirect(url_for('home'))
        else:
            flash("Invalid Credentials","danger")
            return render_template("userlogin.html")


    return render_template("userlogin.html")

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash("Logout SuccessFul","warning")
    return redirect(url_for('login'))


@app.route('/music')
@login_required
def music():
    return render_template('music.html')


@app.route('/quizandgame')
@login_required
def quizandgame():
    return render_template('quizandgame.html')

    
@app.route('/exercises')
@login_required
def exercises():
    return render_template('exercises.html')

@app.route('/quiz')
def quiz():
    return render_template('quiz.html')

@app.route('/game')
def game():
    return render_template('game.html')


@app.route('/analysis',methods=['GET'])
def analysis():
    try:
        # Reading the dataset
        train_df = pd.read_csv('dreaddit-train.csv', encoding='ISO-8859-1')
        
        # Chart 1: Pie chart of subreddits
        values = train_df['subreddit'].value_counts()
        graphJSON = json.dumps({
            "data": [{
                "type": "pie",
                "labels": values.index.tolist(),
                "values": values.values.tolist()
            }],
            "layout": {"title": "Distribution of Subreddits"}
        })
        
        # Chart 2: Stress distribution
        train_df['label_text'] = train_df['label'].map({0: 'Not in Stress', 1: 'In Stress'})
        stress_counts = train_df['label_text'].value_counts()
        graphJSON2 = json.dumps({
            "data": [{
                "type": "bar",
                "x": stress_counts.index.tolist(),
                "y": stress_counts.values.tolist(),
                "marker": {"color": ["#2ca02c", "#d62728"]}
            }],
            "layout": {"title": "Distribution of Stress Type", "bargap": 0.1}
        })
        
        # Chart 3: Average sentiment by subreddit (aggregated)
        sentiment_by_subreddit = (
            train_df.groupby('subreddit', as_index=False)['sentiment']
            .mean()
            .sort_values('sentiment', ascending=False)
        )
        graphJSON3 = json.dumps({
            "data": [{
                "type": "bar",
                "x": sentiment_by_subreddit['subreddit'].tolist(),
                "y": sentiment_by_subreddit['sentiment'].tolist(),
                "text": [f"{v:.2f}" for v in sentiment_by_subreddit['sentiment'].tolist()],
                "textposition": "outside"
            }],
            "layout": {"title": "Average Sentiment by Subreddit", "xaxis": {"title": "subreddit"}, "yaxis": {"title": "sentiment"}}
        })
        
        # Chart 4: Social karma distribution by subreddit
        karma_by_subreddit = (
            train_df.groupby('subreddit', as_index=False)['social_karma']
            .mean()
            .sort_values('social_karma', ascending=False)
        )
        graphJSON4 = json.dumps({
            "data": [{
                "type": "bar",
                "x": karma_by_subreddit['subreddit'].tolist(),
                "y": karma_by_subreddit['social_karma'].tolist()
            }],
            "layout": {"title": "Average Social Karma by Subreddit", "xaxis": {"title": "subreddit"}, "yaxis": {"title": "social_karma"}}
        })
        
        # Chart 5: Confidence histogram
        counts, bins = np.histogram(train_df['confidence'].tolist(), bins=10)
        bin_centers = ((bins[:-1] + bins[1:]) / 2).tolist()
        graphJSON5 = json.dumps({
            "data": [{
                "type": "bar",
                "x": bin_centers,
                "y": counts.tolist()
            }],
            "layout": {"title": "Distribution of Confidence Levels", "xaxis": {"title": "confidence"}, "yaxis": {"title": "count"}, "bargap": 0.1}
        })
        
        # Chart 6: Subreddit distribution
        graphJSON6 = json.dumps({
            "data": [{
                "type": "bar",
                "x": values.index.tolist(),
                "y": values.values.tolist()
            }],
            "layout": {"title": "Distribution of Mental Health Issues by Type", "xaxis": {"title": "subreddit"}, "yaxis": {"title": "count"}, "bargap": 0.1}
        })
        
        return render_template('analysis.html', 
                             graphJSON=graphJSON,
                             graphJSON2=graphJSON2,
                             graphJSON3=graphJSON3,
                             graphJSON4=graphJSON4,
                             graphJSON5=graphJSON5,
                             graphJSON6=graphJSON6)
    except Exception as e:
        return f"Error loading analysis: {str(e)}"
   

@app.route('/database')
@login_required
def view_database():
    if current_user.role != "admin":
        abort(403)
    users = User.query.all()
    health_data = HealthData.query.all()
    stress_predictions = StressPrediction.query.all()
    dashboard_history = DashboardHistory.query.all()
    therapy_sessions = TherapySession.query.all()
    chatbot_logs = ChatbotLog.query.all()
    admin_actions = AdminAction.query.all()
    return render_template(
        'database.html',
        users=users,
        health_data=health_data,
        stress_predictions=stress_predictions,
        dashboard_history=dashboard_history,
        therapy_sessions=therapy_sessions,
        chatbot_logs=chatbot_logs,
        admin_actions=admin_actions,
    )

@app.route('/delete_user/<int:user_id>', methods=['POST'])
@login_required
def delete_user(user_id):
    if current_user.role != "admin":
        abort(403)
    user = User.query.get_or_404(user_id)
    db.session.delete(user)
    db.session.commit()
    flash(f"User '{user.usn}' deleted successfully", "success")
    return redirect(url_for('view_database'))

@app.route('/video')
def video():
    return render_template('video.html')

@app.route('/i')
def i():
    return render_template('stress.html')



@app.route('/stressdetect',methods=['POST'])
def stressdetect():
    # Get form values in the correct order: sleeping_hours, blood_pressure, respiration_rate, heart_rate
    sleeping_hours = float(request.form.get('rr'))  # rr is sleeping hours in the form
    blood_pressure = float(request.form.get('bp'))  # bp is blood pressure
    respiration_rate = float(request.form.get('bo'))  # bo is respiration rate
    heart_rate = float(request.form.get('hr'))  # hr is heart rate
    
    # Create feature array
    features = np.array([[sleeping_hours, blood_pressure, respiration_rate, heart_rate]])
    
    # Validate feature count before scaling
    expected_features = getattr(scaler, "n_features_in_", features.shape[1])
    if expected_features != features.shape[1]:
        msg = (
            f"Model/scaler mismatch: expected {expected_features} features, got {features.shape[1]}. "
            "Regenerate the 4-feature model and scaler using create_simple_model.py."
        )
        return render_template('stress.html', prediction_text3=msg)

    # Scale the features
    scaled_features = scaler.transform(features)
    
    # Make prediction
    prediction = model.predict(scaled_features)[0]

    # Normalize prediction output for different model label types
    if isinstance(prediction, (bytes, bytearray)):
        prediction = prediction.decode("utf-8")

    if isinstance(prediction, (int, np.integer)):
        prediction_label = "Presence" if int(prediction) == 1 else "Absence"
    else:
        prediction_label = str(prediction).strip()

    # Display result based on prediction
    if prediction_label == "Absence":
        data = "You are having Normal Stress!! Take Care of yourself"
    elif prediction_label == "Presence":
        data = "You are having High Stress!! Consult a doctor and get the helpline number from our chatbot"
    else:
        data = f"Unexpected model output: {prediction_label}"
    
    return render_template('stress.html', prediction_text3='Stress Level is: {}'.format(data))


@app.route('/chatbot', methods=['POST'])
def chatbot():
    payload = request.get_json(silent=True) or {}
    message = (payload.get("message") or "").strip()
    response = get_chatbot_response(message)
    return jsonify({"response": response})





if __name__=="__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")