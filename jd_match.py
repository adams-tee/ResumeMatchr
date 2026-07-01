import json
import numpy as np
from sentence_transformers import SentenceTransformer
from models import UserProfile

# 1. Load a pretrained Sentence Transformer model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def get_profile_text(profile: UserProfile) -> str:
    """
    Convert a UserProfile object into a single string representation. UserProfile is referened as profile to access its attributes. The function extracts the name, 
    email, GitHub URL, LinkedIn URL, skills, and experience from the UserProfile object and formats them into a readable string. The skills are joined into a comma-separated list, and each experience entry is formatted with its role, type, company, and bullet points. The final string representation of the profile is returned.
    """
    skills_text = ", ".join([skill.name for skill in profile.skills])
    

    experience_bullets = []
    for exp in profile.experience:
        # We can dynamically inject the 'type' to give the model context!
        header = f"As a {exp.role} ({exp.type}) at {exp.company}:"
        bullets = " ".join(exp.bullet_points)
        experience_bullets.append(f"{header} {bullets}")

    all_experience_text = " ".join(experience_bullets)
    return f"Technical Skills: {skills_text}. Professional Experience: {all_experience_text}"
    # Combine everything into one master semantic string
    

def calculate_match_score(profile_text: str, job_description_text: str) -> float:
    """Calculates the cosine similarity score between your profile and a job."""
    # Turn both blocks of text into vectors (lists of numbers)
    embeddings = model.encode([profile_text, job_description_text])
    
    vec_profile = embeddings[0]
    vec_job = embeddings[1]
    
    # Run the Cosine Similarity math
    similarity = np.dot(vec_profile, vec_job) / (np.linalg.norm(vec_profile) * np.linalg.norm(vec_job))
    return float(similarity)




# --- Test the Matcher Engine ---
if __name__ == "__main__":
    # Load your raw data and validate it through Pydantic
    with open("profile.json", "r") as f:
        raw_data = json.load(f)
    profile = UserProfile(**raw_data)
    
    # Convert your profile into a semantic text summary
    my_semantic_profile = get_profile_text(profile)
    
    # Mock Job Description to test against
    mock_job = """
    Advanced proficiency in Python.
Extensive experience with PostgreSQL.
Hands on experience with LLMs, NLP, and related AI technologies solving real problems
Proven experience working with the MEAN Stack and full stack development in typescript.
Experience with Angular and developing web applications.
Strong knowledge of containerization technologies (e.g. Docker) and CI/CD pipelines, specifically with GitLab.
Familiarity with cloud computing deployment models, especially AWS GovCloud and/or working within a DoD or federal environment.
Demonstrated ability to integrate software solutions with existing business processes, including the ability to interact effectively with APIs.
Knowledge of software development lifecycle and security principles.
Excellent communication and interpersonal skills, with the ability to interact effectively with multiple stakeholders, including senior executives from government and industry.
Ability to manage multiple tasks in a fast-paced environment and prioritize effectively.
Willingness and availability for occasional travel based on project requirements.
    """
    
    # Calculate the score
    score = calculate_match_score(my_semantic_profile, mock_job)
    print("\n" + "="*40)
    print(f"🎯 MATCH SCORE FOR JOB POSTING: {score * 100:.2f}%")
    print("="*40)