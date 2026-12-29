
import os
import streamlit as st
from pypdf import PdfReader
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# -------------------------------
# 1. PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="AI Quiz Generator",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 AI Quiz Generator")
st.write("Generate and attempt AI-powered quizzes on any topic!")

# -------------------------------
# 2. LOAD GEMINI API
# -------------------------------

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    temperature=0.7
)

# -------------------------------
# 3. PYDANTIC MODELS
# -------------------------------

class Question(BaseModel):
    question: str = Field(description="MCQ question")
    options: list[str] = Field(
        description="Exactly four answer options"
    )
    correct_option: int = Field(
        description="Correct option number: 1, 2, 3, or 4"
    )
    explanation: str = Field(
        description="Explanation of the correct answer"
    )


class Quiz(BaseModel):
    topic: str
    difficulty: str
    questions: list[Question]


# -------------------------------
# 4. LANGCHAIN SETUP
# -------------------------------

structured_llm = llm.with_structured_output(Quiz)



prompt = ChatPromptTemplate.from_template("""
You are an expert quiz generator.

Generate exactly {number} multiple-choice questions.

Study Material:
{source_text}

Topic: {topic}
Difficulty: {difficulty}

Rules:
1. Generate questions based on the provided study material.
2. Do not introduce facts that are not supported by the material.
3. Every question must have exactly four options.
4. Only one option must be correct.
5. correct_option must be a number from 1 to 4.
6. Provide a short explanation.
7. Avoid duplicate questions.
""")


quiz_chain = prompt | structured_llm


# -------------------------------
# 5. SESSION STATE
# -------------------------------

if "quiz" not in st.session_state:
    st.session_state.quiz = None

if "submitted" not in st.session_state:
    st.session_state.submitted = False



# -------------------------------
# QUIZ SOURCE SELECTION
# -------------------------------

source_mode = st.radio(
    "Choose Quiz Source",
    ["Topic Based", "PDF Based"],
    horizontal=True
)

uploaded_pdf = None

if source_mode == "PDF Based":

    uploaded_pdf = st.file_uploader(
        "Upload your study PDF",
        type=["pdf"],
        help="Upload a text-based PDF to generate questions."
    )




# -------------------------------
# 6. QUIZ GENERATION FORM
# -------------------------------

st.subheader("⚙️ Create Your Quiz")

with st.form("quiz_form"):

    topic = st.text_input(
    "Enter Quiz Topic",
    placeholder="Example: Python Programming (optional for PDF)"
)

    difficulty = st.selectbox(
        "Select Difficulty",
        ["Easy", "Medium", "Hard"]
    )

    number = st.number_input(
        "Number of Questions",
        min_value=1,
        max_value=20,
        value=5
    )

    generate = st.form_submit_button("🚀 Generate Quiz")


# -------------------------------
# 7. GENERATE QUIZ
# -------------------------------




if generate:

    source_text = ""

    if source_mode == "PDF Based":

        if uploaded_pdf is None:
            st.warning("Please upload a PDF first.")

        else:
            try:
                with st.spinner("Reading your PDF..."):

                    pdf_reader = PdfReader(uploaded_pdf)

                    source_text = "\n".join(
                        page.extract_text() or ""
                        for page in pdf_reader.pages
                    )

                    if not source_text.strip():
                        st.error(
                            "No readable text found. "
                            "This may be a scanned PDF."
                        )
                        st.stop()

                    # Limit text for initial testing
                    source_text = source_text[:30000]

                    if not topic.strip():
                        topic = uploaded_pdf.name.rsplit(".", 1)[0]

            except Exception as e:
                st.error(f"PDF reading failed: {e}")
                st.stop()

    elif not topic.strip():
        st.warning("Please enter a quiz topic.")

    if source_mode == "Topic Based" and topic.strip():

        source_text = (
            "No PDF provided. Generate questions "
            "using your general knowledge about the topic."
        )

    if source_text:

        try:
            with st.spinner("AI is generating your quiz..."):

                result = quiz_chain.invoke({
                    "topic": topic,
                    "difficulty": difficulty,
                    "number": number,
                    "source_text": source_text
                })

                if len(result.questions) != number:
                    raise ValueError(
                        "Incorrect number of questions generated."
                    )

                for q in result.questions:

                    if len(q.options) != 4:
                        raise ValueError(
                            "Each question must have four options."
                        )

                    if q.correct_option not in [1, 2, 3, 4]:
                        raise ValueError(
                            "Invalid correct answer number."
                        )

                st.session_state.quiz = result
                st.session_state.submitted = False

                for key in list(st.session_state.keys()):
                    if key.startswith("answer_"):
                        del st.session_state[key]

            st.success("Quiz generated successfully!")

        except Exception as e:
            st.error(f"Quiz generation failed: {e}")

# -------------------------------
# 8. DISPLAY QUIZ
# -------------------------------

if st.session_state.quiz is not None:

    quiz = st.session_state.quiz

    st.divider()

    st.subheader(f"📝 {quiz.topic} Quiz")

    st.write(f"Difficulty: **{quiz.difficulty}**")
    st.write(f"Total Questions: **{len(quiz.questions)}**")

    st.info("Select one answer for every question.")

    with st.form("attempt_quiz"):

        for i, q in enumerate(quiz.questions):

            st.markdown(f"### Q{i + 1}. {q.question}")

            st.radio(
                "Choose your answer:",
                q.options,
                index=None,
                key=f"answer_{i}"
            )

            st.divider()

        submit = st.form_submit_button("Submit Quiz")


    # -------------------------------
    # 9. CALCULATE RESULTS
    # -------------------------------

    if submit:

        answers = [
            st.session_state.get(f"answer_{i}")
            for i in range(len(quiz.questions))
        ]

        if any(answer is None for answer in answers):
            st.warning("Please answer all questions before submitting.")

        else:
            score = 0

            for i, q in enumerate(quiz.questions):
                selected_number = q.options.index(answers[i]) + 1

                if selected_number == q.correct_option:
                    score += 1

            st.session_state.submitted = True
            st.session_state.score = score
            st.rerun()


    # -------------------------------
    # 10. SHOW RESULTS
    # -------------------------------

    if st.session_state.submitted:

        score = st.session_state.score
        total = len(quiz.questions)
        percentage = (score / total) * 100

        st.divider()
        st.header("🏆 Your Quiz Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Score", f"{score}/{total}")
        col2.metric("Percentage", f"{percentage:.1f}%")
        col3.metric("Correct", score)

        st.progress(percentage / 100)

        if percentage >= 80:
            st.success("Excellent performance! 🌟")
        elif percentage >= 50:
            st.info("Good effort! Keep practicing. 👍")
        else:
            st.warning("Keep learning. You can improve! 💪")

        st.subheader("📚 Answer Review")

        for i, q in enumerate(quiz.questions):

            selected_number = q.options.index(
                st.session_state[f"answer_{i}"]
            ) + 1

            correct_number = q.correct_option

            st.markdown(f"### Q{i + 1}. {q.question}")

            st.write(
                f"Your Answer: {q.options[selected_number - 1]}"
            )

            st.write(
                f"Correct Answer: {q.options[correct_number - 1]}"
            )

            if selected_number == correct_number:
                st.success("Correct Answer!")
            else:
                st.error("Incorrect Answer!")

            st.info(f"Explanation: {q.explanation}")

        st.divider()
        st.subheader("Final Performance Report")

        st.write(f"Topic: {quiz.topic}")
        st.write(f"Difficulty: {quiz.difficulty}")
        st.write(f"Total Questions: {total}")
        st.write(f"Correct Answers: {score}")
        st.write(f"Wrong Answers: {total - score}")
        st.write(f"Final Percentage: {percentage:.1f}%")

        if st.button("🔄 Generate Another Quiz"):
            st.session_state.quiz = None
            st.session_state.submitted = False
            st.rerun()
