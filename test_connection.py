
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
import os
from dotenv import load_dotenv

load_dotenv()

connection_url = URL.create(
    drivername="mysql+mysqlconnector",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST"),
    database=os.getenv("DB_NAME")
)

engine = create_engine(connection_url)

try:
    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT COUNT(*) FROM diabetes_data")
        )

        print("SQLAlchemy Connected Successfully!")
        print("Total Records:", result.scalar())

except Exception as e:
    print("Connection Error:", e)

finally:
    engine.dispose()
