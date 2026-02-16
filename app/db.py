import os
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

def get_connection():
    """Get a database connection"""
    return psycopg2.connect(DATABASE_URL)

def get_db_cursor():
    """Get a database cursor with RealDictCursor for named column access"""
    conn = get_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    return conn, cur

def init_db():
    """Initialize database tables"""
    conn, cur = get_db_cursor()
    
    try:
        # Create groups table
        cur.execute("""
            CREATE TABLE IF NOT EXISTS groups (
                group_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at BIGINT NOT NULL
            )
        """)
        
        # Create persons table - with composite primary key (person_id, group_id)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS persons (
                person_id TEXT NOT NULL,
                group_id TEXT NOT NULL REFERENCES groups(group_id) ON DELETE CASCADE,
                name TEXT,
                created_at BIGINT NOT NULL,
                PRIMARY KEY (person_id, group_id)
            )
        """)
        
        # Create face_embeddings table - update foreign key reference
        cur.execute("""
            CREATE TABLE IF NOT EXISTS face_embeddings (
                id BIGSERIAL PRIMARY KEY,
                person_id TEXT NOT NULL,
                group_id TEXT NOT NULL,
                embedding BYTEA NOT NULL,
                embedding_dim INT NOT NULL,
                created_at BIGINT NOT NULL,
                FOREIGN KEY (person_id, group_id) REFERENCES persons(person_id, group_id) ON DELETE CASCADE
            )
        """)
        
        # Create indexes for better performance
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_persons_group_id ON persons(group_id)
        """)
        
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_face_embeddings_person_group ON face_embeddings(person_id, group_id)
        """)
        
        # Index on created_at for delta syncing
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_face_embeddings_created_at ON face_embeddings(created_at)
        """)
        
        conn.commit()
        print("Database initialized successfully")
        
    except Exception as e:
        print(f"Error initializing database: {e}")
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()