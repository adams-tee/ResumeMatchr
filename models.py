from pydantic import BaseModel, Field
from typing import List, Optional

class Skill(BaseModel):
    name: str = Field(..., description="Name of the technology or framework, e.g., Python, React")
    category: str = Field(..., description="e.g., Backend, Frontend, Cloud, Soft Skill")

class Experience(BaseModel):
    type: str
    company: str
    role: str
    location: str
    start_date: str  # e.g., "2024-01"
    end_date: Optional[str] = "Present"
    bullet_points: List[str] = Field(..., description="Achievements and tasks in this role")

class UserProfile(BaseModel):
    name: str
    email: str
    github_url: Optional[str] = None
    linkedin_url: Optional[str] = None
    skills: List[Skill]
    experience: List[Experience]