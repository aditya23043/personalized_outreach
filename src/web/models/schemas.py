from pydantic import BaseModel, HttpUrl
from typing import Optional


class Prospect(BaseModel):
    name: str
    role: str = ""
    company: str
    company_url: Optional[HttpUrl] = None
    offer_context: str = ""


class Signal(BaseModel):
    headline: str
    description: str
    why_it_matters: str
    date: Optional[str] = None
    evidence_quote: str
    url: HttpUrl
    confidence: str
