# 🎮 X O – Full AI Project  
### Alpha–Beta Pruning • Heuristic & Machine Learning Evaluation

A complete **Tic-Tac-Toe (X O)** project built using **HTML, CSS, and JavaScript**, designed to demonstrate **game AI search**, **evaluation functions**, and **machine-learned decision making**, fully aligned with the assignment requirements.

---

## ✨ Project Overview

This project implements a **3×3 Tic-Tac-Toe game** where a human player competes against an AI agent.  
The AI uses **Minimax with Alpha–Beta Pruning** and supports **two evaluation strategies**:
- 📌 A **Classical Heuristic Evaluation**
- 📈 A **Machine-Learned Evaluation** trained from a CSV dataset

In addition to the game itself, the project includes **dataset analysis tools**, **model evaluation**, and **manual prediction experiments** for deeper understanding and transparency.

---

## 🧠 AI Game Engine

### 🎯 Core Game Features
- ✅ 3×3 Tic-Tac-Toe environment
- ✅ Legal move validation
- ✅ Win, loss, and draw detection
- 🎭 Player can choose:
  - Human = **X**
  - Human = **O**

### 🤖 AI Logic
- Uses **Minimax with Alpha–Beta Pruning**
- Supports **difficulty levels** by changing search depth:
  - 🟢 Easy (Depth 1)
  - 🟡 Normal (Depth 3)
  - 🔴 Hard (Depth 9)

### 🔍 Evaluation Functions
- **Classical Heuristic**
  - Based on near-win states
  - Center control
  - Corner control
  - Mark count difference
- **Machine-Learned Evaluation**
  - Logistic Regression
  - Trained directly from a CSV dataset in the browser
  - Produces a probability of X winning

The user can switch between evaluation modes at runtime.

---

## 📊 AI Explainability (Move Scores)

To make the AI decision process transparent:
- 📌 The score of **every legal AI move** is calculated
- ⭐ The **best move** is highlighted
- 🧾 Scores are shown:
  - On the board cells
  - In a dedicated side panel

---

## 🗂️ Dataset Tools

### 📤 CSV Upload
- Upload `tictactoe_dataset.csv`
- Preview the first 10 rows
- View the full dataset in a scrollable list

### 🔎 Dataset Search
- Search by feature values or label
- Real-time filtering

### ✅ Model Evaluation
- Calculates **Accuracy**
- Displays:
  - Correct predictions / Total rows
- Compares against **baseline models**:
  - Always predict `1`
  - Always predict `0`

---

## 📈 Machine Learning Training

- Implements **Logistic Regression** from scratch (no libraries)
- Normalizes features:
  - `f1_X_count / 9`
  - `f2_O_count / 9`
  - `f3_X_almost_win / 2`
  - `f4_O_almost_win / 2`
  - `f5_X_center`
  - `f6_X_corners / 4`
- Trains directly in the browser
- Displays **training accuracy**
- Can be used as the evaluation function inside Alpha–Beta search

> If ML mode is selected before training, the system automatically falls back to the heuristic evaluation.

---

## 🧪 Manual Prediction Lab

A separate experimental interface allows manual testing of feature values:
- Manual input of all six features
- Predicts whether **X is likely to win**
- Displays:
  - 🏷️ Prediction label
  - 📊 Confidence bar
  - 📌 Confidence badge (High / Medium / Low)
  - 🧠 Decision breakdown explaining why the prediction was made
  - ✨ Highlighting of influential features

### 🕘 Manual Prediction History
- Stores all manual predictions during the session
- Displays inputs, result, confidence, and timestamp
- Includes a **Clear History** button

---

## 🕹️ X O Game History

- Logs every move during the game:
  - Move number
  - Player (X or O)
  - Board position (row, column, index)
  - Time of move
- Includes a **Clear X O History** button
- Helps visualize the full game progression

---

## 📁 Project Structure

project-folder/
├── index.html
├── style.css
├── script.js
└── tictactoe_dataset.csv (uploaded from UI)



---

## 🚀 How to Run

### Option 1: Direct Run
1. Place `index.html`, `style.css`, and `script.js` in the same folder
2. Open `index.html` in your browser
3. Upload `tictactoe_dataset.csv` using the interface

### Option 2: Live Server (Recommended)
1. Open the project folder in VS Code
2. Install **Live Server**
3. Right-click `index.html` → **Open with Live Server**

---

## 📄 Dataset Format

The CSV file must follow this exact column order:

```csv
f1_X_count,f2_O_count,f3_X_almost_win,f4_O_almost_win,f5_X_center,f6_X_corners,label
label = 1 → X is likely to win

label = 0 → X is not likely to win

| Requirement                           | Status  |
| ------------------------------------- | ------- | 
| Game environment                      | ✅      |
| Legal moves                           | ✅      |
| Win/Loss/Draw detection               | ✅      |
| Alpha–Beta Pruning                    | ✅      |
| Difficulty levels                     | ✅      |
| Two evaluation functions              | ✅      |
| Machine-learned evaluation            | ✅      |
| Dataset accuracy evaluation           | ✅      |
| Explainable AI decisions              | ✅      |
| Additional analysis & UI improvements | ✅      |

🛠️ Technologies Used
🌐 HTML5

🎨 CSS3

⚡ Vanilla JavaScript

🧠 Minimax + Alpha–Beta Pruning

📈 Logistic Regression (from scratch)

👤 Author
Mu’men R Hijazi
Software Engineering