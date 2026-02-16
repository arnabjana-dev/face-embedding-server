from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

# Group Schemas
class GroupCreate(BaseModel):
    group_id: str = Field(..., description="Group ID provided by user")
    name: str = Field(..., description="Group name")

class GroupResponse(BaseModel):
    group_id: str
    name: str
    created_at: int
    success: bool = True

# Person Schemas
class PersonCreate(BaseModel):
    person_id: str = Field(..., description="Person ID provided by user")
    group_id: str = Field(..., description="Group ID this person belongs to")
    name: Optional[str] = Field(None, description="Person's display name")

class PersonResponse(BaseModel):
    person_id: str
    group_id: str
    name: Optional[str]
    created_at: int
    success: bool = True

# Face Embedding Schemas
class FaceAddRequest(BaseModel):
    person_id: str
    group_id: str  # Included for validation that person belongs to this group
    # Images will be uploaded as files, not in JSON

class FaceAddResponse(BaseModel):
    person_id: str
    group_id: str
    face_ids: List[int]  # List of auto-generated face embedding IDs
    embedding_count: int
    success: bool = True

class GroupEmbeddingsResponse(BaseModel):
    group_id: str
    group_name: str
    person_count: int
    total_face_count: int
    persons: List[Dict[str, Any]]  # Will contain person info with their embeddings
    success: bool = True

# Error Response
class ErrorResponse(BaseModel):
    success: bool = False
    error: str
    detail: Optional[str] = None

class DeltaSyncRequest(BaseModel):
    last_sync_timestamp: Optional[int] = Field(None, description="Timestamp of last sync. If None, returns all")
    limit: Optional[int] = Field(100, description="Maximum number of records to return", ge=1, le=1000)

class FaceEmbeddingDeltaResponse(BaseModel):
    id: int
    person_id: str
    group_id: str
    embedding: str  # Hex string of embedding bytes
    embedding_dim: int
    created_at: int
    operation: str = "insert"  # For future: "insert", "update", "delete"

class GroupDeltaResponse(BaseModel):
    group_id: str
    group_name: str
    last_sync_timestamp: int  # Current server timestamp for next sync
    has_more: bool  # Whether there are more records beyond this batch
    total_count: int
    embeddings: List[FaceEmbeddingDeltaResponse]
    success: bool = True

# Update PersonEmbeddingsResponse to include group_id in embeddings
class FaceEmbeddingResponse(BaseModel):
    id: int
    person_id: str
    group_id: str  # Added group_id
    embedding: str  # Hex string of embedding bytes
    embedding_dim: int
    created_at: int

class PersonEmbeddingsResponse(BaseModel):
    person_id: str
    group_id: str
    name: Optional[str]
    face_count: int
    embeddings: List[FaceEmbeddingResponse]
    success: bool = True

# Add new error response for validation
class ValidationErrorResponse(BaseModel):
    success: bool = False
    error: str
    field_errors: Optional[Dict[str, str]] = None