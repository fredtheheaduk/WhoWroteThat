import numpy as np
import pandas as pd
from sqlalchemy import create_engine
import os


def load_data():
    df = pd.read_csv("data/raw/population/blogtext.csv")

    df = df.rename(columns={"id": "authorid"})

    return df


def save_to_postgres(df):

    # PostgreSQL connection
    username = "postgres"
    password = os.getenv("POSTGRES_PASSWORD")
    # In bash: set POSTGRES_PASSWORD=your_password

    host = "localhost"
    port = "5432"
    database = "blogs"

    # Create connection engine
    engine = create_engine(
        f"postgresql+psycopg2://{username}:{password}@{host}:{port}/{database}"
    )

    # Write dataframe to PostgreSQL
    df.to_sql(
    name="blogtext",
    con=engine,
    if_exists="replace",
    index=False,
    chunksize=10000,
    method="multi"
)

    print("Data loaded into PostgreSQL successfully!")


def main():

    df = load_data()

    save_to_postgres(df)


if __name__ == "__main__":
    main()