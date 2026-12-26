from typing import List, Literal, Optional
from pydantic import BaseModel, Field, model_validator

Language = Literal["python", "c", "cpp", "dockerfile", "unknown"]
Severity = Literal["critical", "high", "medium", "low", "info"]
Category = Literal[
    "security",
    "memory",
    "bug",
    "performance",
    "best_practice",
    "container_security",
]
AuditStatus = Literal["issues_found", "clean", "insufficient_context"]


class Finding(BaseModel):
    id: str = Field(..., description="Benzersiz bulgu kimliği (örn. F1, F2)")
    line_start: int = Field(..., ge=1, description="Sorunun başladığı satır numarası")
    line_end: int = Field(..., ge=1, description="Sorunun bittiği satır numarası")
    severity: Severity
    category: Category
    title: str = Field(..., min_length=3, max_length=120)
    explanation: str = Field(..., min_length=5, description="Hatanın neden riskli olduğu")
    fix_suggestion: str = Field(..., min_length=5, description="Somut düzeltme önerisi")
    rule_ref: Optional[str] = Field(
        default=None,
        description="Varsa eşleşen kural bankası kodu (örn. PY-SEC-01)",
    )
    confidence: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_line_range(self) -> "Finding":
        if self.line_end < self.line_start:
            self.line_end = self.line_start
        return self


class AuditReport(BaseModel):
    detected_language: Language
    status: AuditStatus
    summary: str = Field(..., min_length=5)
    prompt_injection_detected: bool = False
    risk_score: int = Field(..., ge=0, le=100)
    findings: List[Finding] = Field(default_factory=list)
    fixed_code: Optional[str] = None

    @model_validator(mode="after")
    def check_status_consistency(self) -> "AuditReport":
        if self.status == "clean" and len(self.findings) > 0:
            raise ValueError("status='clean' iken findings listesi boş olmalıdır.")
        if self.status == "issues_found" and len(self.findings) == 0:
            raise ValueError("status='issues_found' iken en az bir bulgu olmalıdır.")
        return self
