from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Query
from fastapi.responses import JSONResponse
from typing import List, Optional
import time

from app.db import get_db_cursor, init_db
from app.face_model import face_model
from app import schemas
from app.utils import (
    preprocess_image, l2_normalize, embedding_to_bytes,
    bytes_to_embedding, get_current_timestamp, validate_image,
    EMBEDDING_DIM
)

# Initialize FastAPI app
app = FastAPI(
    title="Face Embedding Server",
    description="Production-ready face embedding server with group/person management",
    version="1.0.0"
)

# Initialize database on startup
@app.on_event("startup")
async def startup_event():
    """Initialize database tables on startup"""
    try:
        init_db()
        print("Application started successfully")
    except Exception as e:
        print(f"Error during startup: {e}")
        raise

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": get_current_timestamp()}

# Group endpoints
@app.post("/groups", response_model=schemas.GroupResponse)
async def create_group(group: schemas.GroupCreate):
    """
    Create a new group
    - **group_id**: Unique identifier for the group (provided by user)
    - **name**: Display name for the group
    """
    conn, cur = get_db_cursor()
    
    try:
        # Check if group already exists
        cur.execute(
            "SELECT group_id FROM groups WHERE group_id = %s",
            (group.group_id,)
        )
        if cur.fetchone():
            raise HTTPException(status_code=400, detail="Group already exists")
        
        # Insert new group
        timestamp = get_current_timestamp()
        cur.execute(
            """
            INSERT INTO groups (group_id, name, created_at)
            VALUES (%s, %s, %s)
            RETURNING group_id, name, created_at
            """,
            (group.group_id, group.name, timestamp)
        )
        
        result = cur.fetchone()
        conn.commit()
        
        return schemas.GroupResponse(
            group_id=result["group_id"],
            name=result["name"],
            created_at=result["created_at"]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error creating group: {str(e)}")
    finally:
        cur.close()
        conn.close()

@app.delete("/groups/{group_id}")
async def delete_group(group_id: str):
    """
    Delete a group and all associated persons and face embeddings
    """
    conn, cur = get_db_cursor()
    
    try:
        # Check if group exists
        cur.execute(
            "SELECT group_id FROM groups WHERE group_id = %s",
            (group_id,)
        )
        if not cur.fetchone():
            raise HTTPException(status_code=404, detail="Group not found")
        
        # Delete group (cascade will delete persons and embeddings)
        cur.execute(
            "DELETE FROM groups WHERE group_id = %s RETURNING group_id",
            (group_id,)
        )
        
        deleted = cur.fetchone()
        conn.commit()
        
        return {"success": True, "message": f"Group {group_id} deleted successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error deleting group: {str(e)}")
    finally:
        cur.close()
        conn.close()

# Person endpoints - UPDATED with composite key
@app.post("/persons", response_model=schemas.PersonResponse)
async def create_person(person: schemas.PersonCreate):
    """
    Create a new person in a group
    - **person_id**: Unique identifier for the person within the group
    - **group_id**: Group this person belongs to
    - **name**: Optional display name
    
    Note: Same person_id can exist in different groups
    """
    conn, cur = get_db_cursor()
    
    try:
        # Check if group exists
        cur.execute(
            "SELECT group_id FROM groups WHERE group_id = %s",
            (person.group_id,)
        )
        if not cur.fetchone():
            raise HTTPException(status_code=404, detail="Group not found")
        
        # Check if person already exists in THIS group
        cur.execute(
            "SELECT person_id FROM persons WHERE person_id = %s AND group_id = %s",
            (person.person_id, person.group_id)
        )
        if cur.fetchone():
            raise HTTPException(
                status_code=400, 
                detail=f"Person '{person.person_id}' already exists in group '{person.group_id}'"
            )
        
        # Insert new person
        timestamp = get_current_timestamp()
        cur.execute(
            """
            INSERT INTO persons (person_id, group_id, name, created_at)
            VALUES (%s, %s, %s, %s)
            RETURNING person_id, group_id, name, created_at
            """,
            (person.person_id, person.group_id, person.name, timestamp)
        )
        
        result = cur.fetchone()
        conn.commit()
        
        return schemas.PersonResponse(
            person_id=result["person_id"],
            group_id=result["group_id"],
            name=result["name"],
            created_at=result["created_at"]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error creating person: {str(e)}")
    finally:
        cur.close()
        conn.close()

@app.delete("/persons/{person_id}")
async def delete_person(person_id: str, group_id: str = Query(..., description="Group ID for validation")):
    """
    Delete a person and all their face embeddings
    - **person_id**: ID of the person to delete
    - **group_id**: Group ID for validation (required as query parameter)
    """
    conn, cur = get_db_cursor()
    
    try:
        # Check if person exists and belongs to the group
        cur.execute(
            "SELECT person_id FROM persons WHERE person_id = %s AND group_id = %s",
            (person_id, group_id)
        )
        if not cur.fetchone():
            raise HTTPException(status_code=404, detail="Person not found in this group")
        
        # Delete person (cascade will delete embeddings)
        cur.execute(
            "DELETE FROM persons WHERE person_id = %s AND group_id = %s RETURNING person_id",
            (person_id, group_id)
        )
        
        deleted = cur.fetchone()
        conn.commit()
        
        return {
            "success": True, 
            "message": f"Person {person_id} deleted successfully from group {group_id}"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error deleting person: {str(e)}")
    finally:
        cur.close()
        conn.close()

# Face endpoints - UPDATED with group_id in embeddings
@app.post("/faces", response_model=schemas.FaceAddResponse)
async def add_faces(
    person_id: str = Form(...),
    group_id: str = Form(...),
    files: List[UploadFile] = File(..., description="Multiple face images")
):
    """
    Add multiple face images for a person
    - **person_id**: ID of the person
    - **group_id**: Group ID for validation
    - **files**: Multiple image files (JPEG, PNG, etc.) - max 10 images
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")
    
    if len(files) > 10:  # Limit to 10 images per request
        raise HTTPException(status_code=400, detail="Maximum 10 images per request")
    
    conn, cur = get_db_cursor()
    
    try:
        # Verify person exists and belongs to the group
        cur.execute(
            "SELECT person_id FROM persons WHERE person_id = %s AND group_id = %s",
            (person_id, group_id)
        )
        if not cur.fetchone():
            raise HTTPException(
                status_code=404, 
                detail=f"Person '{person_id}' not found in group '{group_id}'"
            )
        
        face_ids = []
        timestamp = get_current_timestamp()
        
        for file in files:
            # Validate file is an image
            if not file.content_type or not file.content_type.startswith('image/'):
                raise HTTPException(
                    status_code=400, 
                    detail=f"File {file.filename} is not an image (content-type: {file.content_type})"
                )
            
            # Read and process image
            image_bytes = await file.read()
            
            try:
                # Preprocess image
                input_tensor = preprocess_image(image_bytes)
                
                # Generate embedding
                embedding = face_model.run_inference(input_tensor)[0]
                embedding = l2_normalize(embedding)
                
                # Convert to bytes for storage
                embedding_bytes = embedding_to_bytes(embedding)
                
                # Insert into database - now includes group_id
                cur.execute(
                    """
                    INSERT INTO face_embeddings (person_id, group_id, embedding, embedding_dim, created_at)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (person_id, group_id, embedding_bytes, EMBEDDING_DIM, timestamp)
                )
                
                result = cur.fetchone()
                face_ids.append(result["id"])
                
            except Exception as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Error processing image {file.filename}: {str(e)}"
                )
        
        conn.commit()
        
        return schemas.FaceAddResponse(
            person_id=person_id,
            group_id=group_id,
            face_ids=face_ids,
            embedding_count=len(face_ids)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=f"Error adding faces: {str(e)}")
    finally:
        cur.close()
        conn.close()

# Retrieval endpoints - UPDATED with group_id
@app.get("/persons/{person_id}/embeddings", response_model=schemas.PersonEmbeddingsResponse)
async def get_person_embeddings(
    person_id: str, 
    group_id: str = Query(..., description="Group ID for validation")
):
    """
    Get all face embeddings for a specific person
    - **person_id**: ID of the person
    - **group_id**: Group ID (required as query parameter)
    """
    conn, cur = get_db_cursor()
    
    try:
        # Get person info
        cur.execute(
            """
            SELECT p.person_id, p.group_id, p.name, g.name as group_name
            FROM persons p
            JOIN groups g ON p.group_id = g.group_id
            WHERE p.person_id = %s AND p.group_id = %s
            """,
            (person_id, group_id)
        )
        
        person = cur.fetchone()
        if not person:
            raise HTTPException(
                status_code=404, 
                detail=f"Person '{person_id}' not found in group '{group_id}'"
            )
        
        # Get all embeddings for this person
        cur.execute(
            """
            SELECT id, person_id, group_id, embedding, embedding_dim, created_at
            FROM face_embeddings
            WHERE person_id = %s AND group_id = %s
            ORDER BY created_at DESC
            """,
            (person_id, group_id)
        )
        
        embeddings = []
        for row in cur.fetchall():
            embeddings.append(schemas.FaceEmbeddingResponse(
                id=row["id"],
                person_id=row["person_id"],
                group_id=row["group_id"],
                embedding=row["embedding"].hex(),
                embedding_dim=row["embedding_dim"],
                created_at=row["created_at"]
            ))
        
        return schemas.PersonEmbeddingsResponse(
            person_id=person_id,
            group_id=group_id,
            name=person["name"],
            face_count=len(embeddings),
            embeddings=embeddings
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving embeddings: {str(e)}")
    finally:
        cur.close()
        conn.close()

@app.get("/groups/{group_id}/embeddings", response_model=schemas.GroupEmbeddingsResponse)
async def get_group_embeddings(group_id: str):
    """
    Get all persons and their face embeddings for a group
    """
    conn, cur = get_db_cursor()
    
    try:
        # Get group info
        cur.execute(
            "SELECT group_id, name FROM groups WHERE group_id = %s",
            (group_id,)
        )
        
        group = cur.fetchone()
        if not group:
            raise HTTPException(status_code=404, detail="Group not found")
        
        # Get all persons in the group with their embeddings
        cur.execute(
            """
            SELECT 
                p.person_id,
                p.name as person_name,
                p.created_at as person_created_at,
                COALESCE(
                    json_agg(
                        json_build_object(
                            'id', fe.id,
                            'person_id', fe.person_id,
                            'group_id', fe.group_id,
                            'embedding', encode(fe.embedding, 'hex'),
                            'embedding_dim', fe.embedding_dim,
                            'created_at', fe.created_at
                        )
                        ORDER BY fe.created_at DESC
                    ) FILTER (WHERE fe.id IS NOT NULL),
                    '[]'::json
                ) as embeddings
            FROM persons p
            LEFT JOIN face_embeddings fe ON p.person_id = fe.person_id AND p.group_id = fe.group_id
            WHERE p.group_id = %s
            GROUP BY p.person_id, p.name, p.created_at
            ORDER BY p.created_at DESC
            """,
            (group_id,)
        )
        
        persons = []
        total_faces = 0
        
        for row in cur.fetchall():
            embeddings = row["embeddings"]
            face_count = len(embeddings)
            total_faces += face_count
            
            persons.append({
                "person_id": row["person_id"],
                "name": row["person_name"],
                "created_at": row["person_created_at"],
                "face_count": face_count,
                "embeddings": embeddings
            })
        
        return schemas.GroupEmbeddingsResponse(
            group_id=group_id,
            group_name=group["name"],
            person_count=len(persons),
            total_face_count=total_faces,
            persons=persons
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving group embeddings: {str(e)}")
    finally:
        cur.close()
        conn.close()

# NEW: Delta sync endpoint for group embeddings
@app.post("/groups/{group_id}/sync", response_model=schemas.GroupDeltaResponse)
async def sync_group_embeddings(
    group_id: str,
    sync_request: schemas.DeltaSyncRequest
):
    """
    Get embeddings for a group that have been added since last sync
    - **group_id**: Group ID
    - **last_sync_timestamp**: Timestamp of last sync (Unix timestamp). If not provided, returns all
    - **limit**: Maximum number of records to return (default: 100, max: 1000)
    
    Returns:
    - embeddings: List of new embeddings since last sync
    - last_sync_timestamp: Current server timestamp for next sync
    - has_more: Whether there are more records beyond this batch
    """
    conn, cur = get_db_cursor()
    
    try:
        # Verify group exists
        cur.execute(
            "SELECT group_id, name FROM groups WHERE group_id = %s",
            (group_id,)
        )
        
        group = cur.fetchone()
        if not group:
            raise HTTPException(status_code=404, detail="Group not found")
        
        # Build query based on last_sync_timestamp
        if sync_request.last_sync_timestamp:
            # Get embeddings created after last_sync_timestamp
            cur.execute(
                """
                SELECT id, person_id, group_id, embedding, embedding_dim, created_at
                FROM face_embeddings
                WHERE group_id = %s AND created_at > %s
                ORDER BY created_at ASC
                LIMIT %s
                """,
                (group_id, sync_request.last_sync_timestamp, sync_request.limit + 1)  # Get one extra to check if there are more
            )
        else:
            # First sync - get all embeddings
            cur.execute(
                """
                SELECT id, person_id, group_id, embedding, embedding_dim, created_at
                FROM face_embeddings
                WHERE group_id = %s
                ORDER BY created_at ASC
                LIMIT %s
                """,
                (group_id, sync_request.limit + 1)  # Get one extra to check if there are more
            )
        
        rows = cur.fetchall()
        
        # Check if there are more records beyond the limit
        has_more = len(rows) > sync_request.limit
        if has_more:
            rows = rows[:sync_request.limit]  # Remove the extra record
        
        # Get current server timestamp for next sync
        current_timestamp = get_current_timestamp()
        
        # Format embeddings for response
        embeddings = []
        for row in rows:
            embeddings.append(schemas.FaceEmbeddingDeltaResponse(
                id=row["id"],
                person_id=row["person_id"],
                group_id=row["group_id"],
                embedding=row["embedding"].hex(),
                embedding_dim=row["embedding_dim"],
                created_at=row["created_at"],
                operation="insert"
            ))
        
        # Get total count of embeddings in group
        cur.execute(
            "SELECT COUNT(*) FROM face_embeddings WHERE group_id = %s",
            (group_id,)
        )
        total_count = cur.fetchone()["count"]
        
        return schemas.GroupDeltaResponse(
            group_id=group_id,
            group_name=group["name"],
            last_sync_timestamp=current_timestamp,
            has_more=has_more,
            total_count=total_count,
            embeddings=embeddings
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error syncing embeddings: {str(e)}")
    finally:
        cur.close()
        conn.close()

# NEW: Get group sync status (just counts, no embeddings)
@app.get("/groups/{group_id}/sync/status")
async def get_group_sync_status(group_id: str):
    """
    Get sync status for a group (counts only, no embeddings)
    Useful for clients to check if they need to sync
    """
    conn, cur = get_db_cursor()
    
    try:
        # Verify group exists
        cur.execute(
            "SELECT group_id, name, created_at FROM groups WHERE group_id = %s",
            (group_id,)
        )
        
        group = cur.fetchone()
        if not group:
            raise HTTPException(status_code=404, detail="Group not found")
        
        # Get total count
        cur.execute(
            "SELECT COUNT(*) FROM face_embeddings WHERE group_id = %s",
            (group_id,)
        )
        total_count = cur.fetchone()["count"]
        
        # Get latest embedding timestamp
        cur.execute(
            """
            SELECT MAX(created_at) as latest_timestamp
            FROM face_embeddings 
            WHERE group_id = %s
            """,
            (group_id,)
        )
        latest = cur.fetchone()
        latest_timestamp = latest["latest_timestamp"] if latest["latest_timestamp"] else group["created_at"]
        
        return {
            "success": True,
            "group_id": group_id,
            "group_name": group["name"],
            "total_embeddings": total_count,
            "group_created_at": group["created_at"],
            "latest_embedding_at": latest_timestamp,
            "server_timestamp": get_current_timestamp()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting sync status: {str(e)}")
    finally:
        cur.close()
        conn.close()

# Error handler
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content=schemas.ErrorResponse(
            success=False,
            error=exc.detail
        ).dict()
    )

@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    return JSONResponse(
        status_code=400,
        content=schemas.ErrorResponse(
            success=False,
            error=str(exc)
        ).dict()
    )