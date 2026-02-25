import os
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()


class DatabaseConfig:
    SOURCE_DB = {
        'host': os.getenv('SOURCE_HOST', 'localhost'),
        'database': os.getenv('SOURCE_DB', 'sap_comercial'),
        'user': os.getenv('SOURCE_USER', 'postgres'),
        'password': os.getenv('SOURCE_PASSWORD', ''),
        'port': os.getenv('SOURCE_PORT', '5432')
    }

    TARGET_DB = {
        'host': os.getenv('TARGET_HOST', 'localhost'),
        'database': os.getenv('TARGET_DB', 'dw_analytics'),
        'user': os.getenv('TARGET_USER', 'postgres'),
        'password': os.getenv('TARGET_PASSWORD', ''),
        'port': os.getenv('TARGET_PORT', '5432')
    }

    @classmethod
    def get_source_engine(cls):
        conn_str = f"postgresql://{cls.SOURCE_DB['user']}:{cls.SOURCE_DB['password']}@{cls.SOURCE_DB['host']}:{cls.SOURCE_DB['port']}/{cls.SOURCE_DB['database']}"
        return create_engine(conn_str)

    @classmethod
    def get_target_engine(cls):
        conn_str = f"postgresql://{cls.TARGET_DB['user']}:{cls.TARGET_DB['password']}@{cls.TARGET_DB['host']}:{cls.TARGET_DB['port']}/{cls.TARGET_DB['database']}"
        return create_engine(conn_str)