import pandas as pd
from sqlalchemy import text
from config.database import DatabaseConfig
from utils.helpers import log_execution_time


class DataExtractor:
    def __init__(self):
        self.engine = DatabaseConfig.get_source_engine()

    @log_execution_time
    def extract_sales_data(self, start_date=None, end_date=None):
        query = """
        SELECT 
            codcli,
            nomcli,
            datemi,
            numnfv,
            codpro,
            qtdfat,
            preuni,
            vlrliq,
            vlrfin,
            codrep,
            codven_nfv,
            tipcli,
            cgccpf,
            cidcli,
            sigufs,
            despro,
            codfam,
            codori
        FROM comercial
        WHERE 1=1
        """

        params = {}
        if start_date:
            query += " AND datemi >= :start_date"
            params['start_date'] = start_date
        if end_date:
            query += " AND datemi <= :end_date"
            params['end_date'] = end_date

        query += " ORDER BY datemi, codcli, numnfv"

        with self.engine.connect() as conn:
            df = pd.read_sql(text(query), conn, params=params)

        return df

    @log_execution_time
    def extract_all_clients(self):
        query = """
        SELECT DISTINCT 
            codcli, 
            nomcli, 
            tipcli, 
            cidcli, 
            sigufs
        FROM vendas_comerciais
        """

        with self.engine.connect() as conn:
            df = pd.read_sql(text(query), conn)

        return df