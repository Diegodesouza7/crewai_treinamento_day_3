# Databricks notebook source
# MAGIC %run "/Brazil/DigitalInsights/Utils/Functions"

# COMMAND ----------

from datetime import date, timedelta, datetime
from pyspark.sql.window import Window
from dateutil.relativedelta import relativedelta
from donnie_de_utils.etl.reading import ReadingIris
from donnie_de_utils.etl.writing import WritingIris
from pyspark.sql import functions as F

# COMMAND ----------

delta_sharing_read_gold = DeltaSharingRead(
    token_kv_name = 'BrewdatSalesDeltaSharingToken',
    api_kv_name   = 'BrewdatSalesDeltaSharingEndpoint'
)

# COMMAND ----------

data = datetime.strptime(datetime.now().strftime('%Y-%m-%d'), '%Y-%m-%d')
data_formatada = data.date()
L90D = (data_formatada - timedelta(days=90)).isoformat()
mes_ref = datetime.strptime(datetime.now().strftime('%Y-%m-%d'), '%Y-%m-%d').strftime('%Y%m')

# COMMAND ----------

data_atual = datetime.now()
data_mes_anterior = data_atual - relativedelta(months=1)
mes_ref_termometro = data_mes_anterior.strftime('%Y%m')

# COMMAND ----------

df_dim_pdv = ReadingIris.read_from_cz('Sales/Lab/DimPdv') \
        .select(
                F.col('cod_unb').cast('long'),
                F.col('cod_pdv').cast('long'),
                'cod_cliente',
                'dt_inclusao_pdv',
                'status_pdv'
                ).filter(F.col('status_pdv') == 'S')

df_customer = ReadingIris.read_from_cz('Sales/DigitalInsights/Rtm/Segmentation/CustomersSegmentation') \
  .select(F.col('cod_unb').cast('long'), F.col('cod_pdv').cast('long'), 'is_ze_delivery', F.col('is_bblack').alias('is_club_b_black'), 'is_ct')

df_dim_programs = ReadingIris.read_from_cz('Sales/CustomerExperience/Core/DimPrograms') \
        .filter(F.col('month_ref') == mes_ref) \
        .select(F.col('cod_unb').alias('cod_cliente').cast('long'), F.col('cod_pdv').cast('long'), 'is_special_partners', 'is_contrato_exclusividade', 'month_ref').dropDuplicates()


df_termometro = (
        delta_sharing_read_gold.read_table(
        share_name = 'brewdat_uc_saz_scus_iris_sales_prod_ds',
        schema_name='gld_saz_sales_termometro', 
        table_name='termometro_de_insatisfacao')
        .filter(F.col('mes_ref') == mes_ref_termometro)
        .select(F.col('cod_unb').cast('long'), F.col('cod_pdv').cast('long'), 'faixa_termometro')
        )
        
df_nps = ReadingIris.read_from_cz('Sales/CustomerExperience/Nps/CustomerBees/Ambev/FatoNpsBeesRota') \
        .select(F.col('cod_unb').cast('long'), F.col('cod_pdv').cast('long'), 'data_da_resposta', 'probabilidade_de_recomendar') \
        .withColumn("data_da_resposta", F.to_date("data_da_resposta")) \
        .filter(F.col('data_da_resposta') >= L90D)

# COMMAND ----------

windowSpec = Window.partitionBy('cod_unb', 'cod_pdv').orderBy(F.col('data_da_resposta').desc())

df_nps_ranked = df_nps.withColumn('row_number', F.row_number().over(windowSpec))
df_nps_last_response = df_nps_ranked.filter(F.col('row_number') == 1).drop('row_number')


df_nps_is_critico = df_nps_last_response.withColumn('is_critico', F.when(F.col('probabilidade_de_recomendar') == 'detrator', 1).otherwise(F.lit(0)))

df_nps_is_critico_revenda = df_nps_is_critico.filter(F.col('cod_unb') >= 1000) \
        .withColumnRenamed('cod_unb', 'cod_cliente')
df_nps_is_critico_sem_revenda = df_nps_is_critico.filter(F.col('cod_unb') < 1000)

# COMMAND ----------

df_dim_unb_pdv = df_dim_pdv.withColumn('unb_pdv', F.concat('cod_unb', F.lit('_'), 'cod_pdv'))

# COMMAND ----------

df_dim_pdv_novo_cadastro = df_dim_unb_pdv.withColumn('is_novo_cadastro', F.when(F.col('dt_inclusao_pdv') >= L90D, 1).otherwise(F.lit(0)))

# COMMAND ----------

df_termometro_super_critico_flag = df_termometro.withColumn('is_super_critico', F.when(F.col('faixa_termometro') == 'Super Crítico', 1).otherwise(0))

# COMMAND ----------

df_join_revenda = (
            df_dim_pdv_novo_cadastro
            .join(df_customer, on=['cod_unb', 'cod_pdv'], how='left')
            .join(df_dim_programs, on=['cod_cliente', 'cod_pdv'], how='left')
            .join(df_termometro_super_critico_flag, on=['cod_unb', 'cod_pdv'], how='left')
            .join(df_nps_is_critico_revenda, on=['cod_cliente', 'cod_pdv'], how='left')
          ).filter(F.col('cod_unb') >= 1000)

df_join_sem_revenda = (
            df_dim_pdv_novo_cadastro
            .join(df_customer, on=['cod_unb', 'cod_pdv'], how='left')
            .join(df_dim_programs, on=['cod_cliente', 'cod_pdv'], how='left')
            .join(df_termometro_super_critico_flag, on=['cod_unb', 'cod_pdv'], how='left')
            .join(df_nps_is_critico_sem_revenda, on=['cod_unb', 'cod_pdv'], how='left')
          ).filter(F.col('cod_unb') < 1000)

# COMMAND ----------

df_final = df_join_revenda.unionByName(df_join_sem_revenda)

# COMMAND ----------

df_final_select = df_final.select(
        'unb_pdv',
        'cod_unb',
        'cod_cliente',
        'cod_pdv',
        'is_novo_cadastro',
        'is_ze_delivery',
        'is_club_b_black',
        'is_ct',
        'is_special_partners',
        'is_contrato_exclusividade',
        'is_super_critico',
        'is_critico'
)

# COMMAND ----------

df_final_select = df_final_select.fillna(0)

# COMMAND ----------

colunas_soma = [
    "is_novo_cadastro",
    "is_ze_delivery",
    "is_club_b_black",
    "is_ct",
    "is_special_partners",
    "is_contrato_exclusividade",
    "is_super_critico",
    "is_critico"
]

df_somado = df_final_select.withColumn("soma_categorias", sum(F.col(c) for c in colunas_soma))

# COMMAND ----------

df_final_categoria = df_somado \
        .filter(F.col("soma_categorias") > 0) \
        .withColumn('insert_date', F.current_timestamp()) \
        .coalesce(1)

# COMMAND ----------

WritingIris.write_in_cz(df=df_final_categoria, path='Sales/DigitalInsights/Enchantment/ClientesEspeciais', mode='overwrite')

# COMMAND ----------

write_in_presto(df=df_final_categoria, path='Sales/DigitalInsights/Enchantment/ClientesEspeciais', schema='enchantment', table_name='clientes_especiais')