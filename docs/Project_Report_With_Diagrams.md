# MindWell – Mental Healthcare Web Application (Project Report)

## Chapter 1: Introduction
### Project Description
MindWell is a web-based mental healthcare system that provides early stress awareness, stress detection, and self-care resources such as music therapy, exercise recommendations, and a chatbot. The system combines data visualization, machine learning-based prediction, and guided self-help content in a single web application.

### Company Profile (If Applicable)
Not applicable for this academic project.

### Problem Statement
Many individuals experience stress but lack accessible, early-stage tools to understand their stress level and obtain self-care guidance. The problem is to design a web application that can analyze stress-related data, predict stress levels, and provide non-clinical support features in an easy-to-use interface.

### Objectives of the Project
- Provide stress analysis and visualization based on dataset insights.
- Predict stress level using a machine learning model.
- Offer self-care features such as music therapy and exercise recommendations.
- Provide a chatbot for basic mental health support queries.
- Maintain a simple, accessible user experience.

### Goals of the Project
- Consolidate mental wellness resources into a single portal.
- Encourage early awareness of stress symptoms.
- Demonstrate end-to-end integration of ML with a web application.

### Scope of the Project
- Web-based platform accessible on desktop and mobile browsers.
- Stress analysis and ML prediction based on provided dataset.
- User login and basic database storage of user credentials.
- Non-clinical support features only; no medical diagnosis.

## Chapter 2: Literature Survey
### Research Papers Referred
- General studies on stress detection using physiological and behavioral signals.
- Prior work on mental health chatbots for basic counseling and FAQ responses.
- Papers on applying KNN and similar classifiers for stress prediction.

### Existing and Proposed System
- Existing systems: Typically separate tools for stress analysis, self-help resources, or chatbots.
- Proposed system: A unified web platform offering stress analysis, ML prediction, self-care resources, and chatbot support.

### Feasibility Study
- Technical feasibility: Flask, HTML/CSS/JS, and Python ML libraries are sufficient.
- Economic feasibility: Uses open-source tools and datasets.
- Operational feasibility: Simple UI and straightforward deployment using standard Python hosting.

### Tools and Technologies Used
- Backend: Python, Flask
- Frontend: HTML, CSS, JavaScript, Bootstrap
- ML: scikit-learn, pandas, numpy
- Database: SQLite
- Visualization: Plotly

### Hardware and Software Requirements
Hardware (minimum):
- CPU: Dual-core processor
- RAM: 4 GB
- Storage: 1 GB free

Software:
- OS: Windows, macOS, or Linux
- Python 3.9+
- Browser: Chrome/Edge/Firefox

## Chapter 3: Software Requirement Specification
### Functional Requirements
- User sign up and login.
- Stress analysis page with data visualization.
- Stress level detection using user inputs.
- Music therapy and exercise recommendation pages.
- Chatbot for mental health related questions.

### Non-Functional Requirements
- Usability: Simple, clear navigation and readable UI.
- Performance: Stress prediction response under 2 seconds on standard hardware.
- Reliability: Consistent prediction and UI response under normal usage.
- Security: Basic protection of user credentials in the database.
- Maintainability: Modular Flask routes and template-based UI.

## Chapter 4: System Design
### System Perspective
The system follows a typical client-server architecture. The frontend collects input and displays results, while the Flask backend handles logic, ML inference, database access, and chatbot responses.

### Context Diagram
```mermaid
flowchart TB
  User((User)) --> MindWell[MindWell Web App]
  MindWell --> User
  MindWell --> DB[(User DB)]
  MindWell --> Model[(ML Model)]
  MindWell --> Dataset[(Stress Dataset)]
```

## Chapter 5: Detailed Design
### Class Diagram
```mermaid
classDiagram
  class User
  User : +int id
  User : +string usn
  User : +string pas

  class FlaskApp
  FlaskApp : +routes()
  FlaskApp : +predict_stress()
  FlaskApp : +render_pages()

  class StressModel
  StressModel : +load_model()
  StressModel : +predict(features)

  class Chatbot
  Chatbot : +load_intents()
  Chatbot : +get_response(message)

  FlaskApp --> StressModel
  FlaskApp --> Chatbot
  FlaskApp --> User
```

### Usecase Diagram
```mermaid
flowchart LR
  User((User))
  Admin((Admin))

  User --> UC1[Sign Up / Login]
  User --> UC2[View Stress Analysis]
  User --> UC3[Detect Stress Level]
  User --> UC4[Use Music Therapy]
  User --> UC5[Use Exercise Recommendations]
  User --> UC6[Chat with Bot]

  Admin --> UC7[View User Database]
  Admin --> UC8[Delete User]
```

### Sequence Diagram
#### Stress Detection
```mermaid
sequenceDiagram
  participant U as User
  participant UI as Web UI
  participant F as Flask Backend
  participant M as ML Model

  U->>UI: Enter inputs
  UI->>F: POST /stressdetect
  F->>M: Scale + Predict
  M-->>F: Stress Label
  F-->>UI: Render stress.html
  UI-->>U: Show result
```

#### Chatbot Interaction
```mermaid
sequenceDiagram
  participant U as User
  participant UI as Web UI
  participant F as Flask Backend
  participant C as Chatbot Engine

  U->>UI: Send message
  UI->>F: POST /chatbot
  F->>C: Embed + match intent
  C-->>F: Best response
  F-->>UI: JSON response
  UI-->>U: Display reply
```

### Activity Diagram
```mermaid
flowchart TD
  Start([Start]) --> Login{Logged in?}
  Login -- No --> Signup[Sign Up]
  Signup --> Login
  Login -- Yes --> Home[Home Page]
  Home --> Analysis[Stress Analysis]
  Home --> Detect[Stress Detection]
  Home --> Therapy[Music/Exercise]
  Home --> Chatbot[Chatbot]
  Analysis --> End([End])
  Detect --> End
  Therapy --> End
  Chatbot --> End
```

### Database Design
The database is redesigned to capture user activity, health metrics, and admin oversight.
Core entities:
- `USER`: user accounts and login credentials.
- `HEALTH_DATA`: user health inputs used for analysis (sleep, BP, respiration, heart rate).
- `STRESS_PREDICTION`: model outputs per user and input record.
- `DASHBOARD_HISTORY`: saved snapshots shown on the dashboard.
- `THERAPY_SESSION`: music/exercise sessions completed by users.
- `CHATBOT_LOG`: chat messages and bot replies.
- `ADMIN`: admin users and management actions.

### ER Diagram (If applicable)
```mermaid
erDiagram
  USER {
    int id PK
    string usn
    string pas
    string role
    string email
    datetime created_at
  }

  HEALTH_DATA {
    int id PK
    int user_id FK
    float sleeping_hours
    float blood_pressure
    float respiration_rate
    float heart_rate
    datetime recorded_at
  }

  STRESS_PREDICTION {
    int id PK
    int user_id FK
    int health_data_id FK
    string stress_label
    float stress_score
    string model_version
    datetime predicted_at
  }

  DASHBOARD_HISTORY {
    int id PK
    int user_id FK
    string summary
    string chart_refs
    datetime created_at
  }

  THERAPY_SESSION {
    int id PK
    int user_id FK
    string session_type
    string session_name
    int duration_minutes
    string notes
    datetime started_at
    datetime ended_at
  }

  CHATBOT_LOG {
    int id PK
    int user_id FK
    string user_message
    string bot_reply
    string intent
    float confidence
    datetime sent_at
  }

  ADMIN {
    int id PK
    int user_id FK
    string action
    string target_type
    int target_id
    datetime action_at
  }

  USER ||--o{ HEALTH_DATA : records
  USER ||--o{ STRESS_PREDICTION : receives
  HEALTH_DATA ||--o{ STRESS_PREDICTION : uses
  USER ||--o{ DASHBOARD_HISTORY : saves
  USER ||--o{ THERAPY_SESSION : completes
  USER ||--o{ CHATBOT_LOG : chats
  USER ||--o{ ADMIN : manages
```

## Chapter 6: Implementation
### Coding Snippets
```python
# Example: stress prediction route (simplified)
@app.route('/stressdetect', methods=['POST'])
def stressdetect():
    features = [float(request.form.get(k)) for k in FEATURE_KEYS]
    scaled = scaler.transform([features])
    prediction = model.predict(scaled)[0]
    return render_template('stress.html', result=prediction)
```

```python
# Example: chatbot response (simplified)
@app.route('/chatbot', methods=['POST'])
def chatbot():
    message = request.json.get('message', '')
    reply = get_chatbot_reply(message)
    return jsonify({'response': reply})
```

### Screen Shots
- Home page with navigation and services.
- Stress analysis charts page.
- Stress detection input and result page.
- Chatbot interface.

## Chapter 7: Software Testing
### Testing Types Used
- Unit testing for utility functions.
- Integration testing for Flask routes.
- UI testing for template rendering and navigation.

### Test Cases
| Test Case ID | Description | Input | Expected Output |
|---|---|---|---|
| TC-01 | Login with valid credentials | Valid user/pass | Redirect to home page |
| TC-02 | Login with invalid credentials | Invalid user/pass | Error message |
| TC-03 | Stress detection | Valid numeric inputs | Stress prediction shown |
| TC-04 | Chatbot response | User message | Relevant response |
| TC-05 | Stress analysis | Dataset available | Charts render correctly |

## Chapter 8: Conclusion
MindWell demonstrates a complete mental healthcare support portal integrating data analysis, ML prediction, and self-care features. The project highlights the feasibility of combining machine learning and web technologies to support early stress awareness.

## Chapter 9: Future Enhancements
- Add secure password hashing and role-based access.
- Improve chatbot with more advanced NLP models.
- Add personalization based on user history.
- Integrate mobile notifications for reminders.
- Expand datasets for better prediction accuracy.
