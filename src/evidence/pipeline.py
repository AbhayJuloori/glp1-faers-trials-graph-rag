"""Bronze -> silver -> gold Delta tables for FAERS reports, trials and drug labels.

bronze_*  raw records as delivered, plus source file and ingest time
silver_*  typed, deduplicated, one row per business key
gold_*    tables the agent and the graph read (exported to parquet as well)

Run: python -m evidence.pipeline
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from evidence import config
from evidence.spark import get_spark

GLP1_REGEX = "(?i)" + "|".join(p.pattern for p in config.DRUG_PATTERNS.values())


def drug_key_col(col):
    expr = F.lit(None).cast("string")
    for key, pat in reversed(list(config.DRUG_PATTERNS.items())):
        expr = F.when(col.rlike("(?i)" + pat.pattern), F.lit(key)).otherwise(expr)
    return expr


def table(name: str) -> str:
    return str(config.LAKE / name)


def write(df: DataFrame, name: str) -> int:
    df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(table(name))
    return df.sparkSession.read.format("delta").load(table(name)).count()


# ---------------------------------------------------------------- bronze

def bronze(spark: SparkSession) -> dict:
    counts = {}
    faers = (
        spark.read.json(str(config.RAW / "faers" / "*.jsonl.gz"))
        .withColumn("_source_file", F.input_file_name())
        .withColumn("_ingested_at", F.current_timestamp())
    )
    counts["bronze_faers"] = write(faers, "bronze_faers")

    trials = (
        spark.read.option("multiLine", True).json(str(config.RAW / "trials" / "*.json.gz"))
        .withColumn("_source_file", F.input_file_name())
        .withColumn("_ingested_at", F.current_timestamp())
    )
    counts["bronze_trials"] = write(trials, "bronze_trials")

    labels = (
        spark.read.json(str(config.RAW / "labels" / "*.jsonl.gz"))
        .withColumn("_source_file", F.input_file_name())
        .withColumn("_ingested_at", F.current_timestamp())
    )
    counts["bronze_labels"] = write(labels, "bronze_labels")
    return counts


# ---------------------------------------------------------------- silver

def silver_faers(spark: SparkSession) -> dict:
    b = spark.read.format("delta").load(table("bronze_faers"))
    # The bulk files repeat a report when a follow up arrives in a later quarter:
    # keep the highest version, then the latest receive date.
    w = Window.partitionBy("safetyreportid").orderBy(
        F.col("safetyreportversion").cast("int").desc_nulls_last(), F.col("receivedate").desc()
    )
    latest = b.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")

    reports = latest.select(
        "safetyreportid",
        F.col("safetyreportversion").cast("int").alias("version"),
        F.to_date("receivedate", "yyyyMMdd").alias("receive_date"),
        (F.col("serious").cast("int") == 1).alias("serious"),
        (F.col("seriousnessdeath").cast("int") == 1).alias("death"),
        (F.col("seriousnesshospitalization").cast("int") == 1).alias("hospitalization"),
        F.col("occurcountry").alias("country"),
        F.col("primarysource.qualification").cast("int").alias("reporter_qualification"),
        F.col("patient.patientsex").cast("int").alias("sex"),
        F.col("patient.patientonsetage").cast("double").alias("age"),
        F.col("patient.patientonsetageunit").cast("int").alias("age_unit"),
        F.col("companynumb").alias("company_number"),
        "_source_file",
    )

    drugs = (
        latest.select("safetyreportid", F.posexplode("patient.drug").alias("drug_seq", "d"))
        .select(
            "safetyreportid",
            "drug_seq",
            F.upper(F.col("d.medicinalproduct")).alias("medicinal_product"),
            F.upper(F.col("d.activesubstance.activesubstancename")).alias("active_substance"),
            F.array_join(F.col("d.openfda.generic_name"), "|").alias("openfda_generic"),
            F.array_join(F.col("d.openfda.brand_name"), "|").alias("openfda_brand"),
            F.col("d.drugcharacterization").cast("int").alias("characterization"),
            F.col("d.drugindication").alias("indication"),
        )
        .withColumn(
            "_name_text",
            F.concat_ws(" ", "medicinal_product", "active_substance", "openfda_generic", "openfda_brand"),
        )
        .withColumn("drug_key", drug_key_col(F.col("_name_text")))
        .withColumn("compounded", F.coalesce(F.col("medicinal_product").rlike("(?i)" + config.COMPOUNDED.pattern), F.lit(False)))
        .withColumn("primary_suspect", F.col("characterization") == 1)
        .drop("_name_text")
    )

    reactions = latest.select(
        "safetyreportid", F.explode("patient.reaction").alias("r")
    ).select(
        "safetyreportid",
        F.upper(F.trim("r.reactionmeddrapt")).alias("reaction_pt"),
        F.col("r.reactionoutcome").cast("int").alias("reaction_outcome"),
    ).dropDuplicates(["safetyreportid", "reaction_pt"])

    return {
        "bronze_faers_distinct_ids": b.select("safetyreportid").distinct().count(),
        "silver_faers_reports": write(reports, "silver_faers_reports"),
        "silver_faers_drugs": write(drugs, "silver_faers_drugs"),
        "silver_faers_reactions": write(reactions, "silver_faers_reactions"),
    }


def silver_trials(spark: SparkSession) -> dict:
    b = spark.read.format("delta").load(table("bronze_trials"))
    p = "protocolSection"
    t = b.select(
        F.col(f"{p}.identificationModule.nctId").alias("nct_id"),
        F.col(f"{p}.identificationModule.briefTitle").alias("title"),
        F.col(f"{p}.identificationModule.officialTitle").alias("official_title"),
        F.col(f"{p}.statusModule.overallStatus").alias("status"),
        F.col(f"{p}.statusModule.startDateStruct.date").alias("start_date"),
        F.col(f"{p}.statusModule.primaryCompletionDateStruct.date").alias("primary_completion_date"),
        F.col(f"{p}.statusModule.lastUpdatePostDateStruct.date").alias("last_update"),
        F.col(f"{p}.designModule.studyType").alias("study_type"),
        F.array_join(F.col(f"{p}.designModule.phases"), "|").alias("phases"),
        F.col(f"{p}.designModule.enrollmentInfo.count").cast("int").alias("enrollment"),
        F.col(f"{p}.sponsorCollaboratorsModule.leadSponsor.name").alias("lead_sponsor"),
        F.col(f"{p}.sponsorCollaboratorsModule.leadSponsor.class").alias("sponsor_class"),
        F.col(f"{p}.descriptionModule.briefSummary").alias("brief_summary"),
        F.col(f"{p}.conditionsModule.conditions").alias("conditions"),
        F.col(f"{p}.conditionsModule.keywords").alias("keywords"),
        F.transform(F.col(f"{p}.armsInterventionsModule.interventions"), lambda x: x["name"]).alias("interventions"),
        F.transform(F.col(f"{p}.armsInterventionsModule.interventions"), lambda x: x["description"]).alias(
            "intervention_descriptions"
        ),
        F.transform(F.col(f"{p}.outcomesModule.primaryOutcomes"), lambda x: x["measure"]).alias("primary_outcomes"),
        F.col("hasResults").alias("has_results"),
    ).dropDuplicates(["nct_id"])

    name_text = F.concat_ws(" ", F.array_join("interventions", " "), F.array_join("intervention_descriptions", " "))
    t = t.withColumn(
        "drug_keys",
        F.filter(
            F.array(*[F.when(name_text.rlike("(?i)" + pat.pattern), F.lit(k)) for k, pat in config.DRUG_PATTERNS.items()]),
            lambda x: x.isNotNull(),
        ),
    )
    return {"bronze_trials": b.count(), "silver_trials": write(t, "silver_trials")}


def silver_labels(spark: SparkSession) -> dict:
    b = spark.read.format("delta").load(table("bronze_labels"))
    present = [s for s in config.LABEL_SECTIONS if s in b.columns]
    # openFDA serves the latest SPL version per set_id; enforce it anyway.
    w = Window.partitionBy("set_id").orderBy(F.col("version").cast("int").desc())
    latest = b.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1")
    stack = ", ".join(f"'{s}', array_join({s}, '\\n')" for s in present)
    sections = latest.select(
        "set_id",
        F.col("version").cast("int").alias("version"),
        F.col("effective_time"),
        F.array_join("openfda.brand_name", "|").alias("brand"),
        F.array_join("openfda.generic_name", "|").alias("generic"),
        F.array_join("openfda.manufacturer_name", "|").alias("manufacturer"),
        F.expr(f"stack({len(present)}, {stack}) as (section, text)"),
    ).filter(F.col("text").isNotNull())
    sections = sections.withColumn(
        "drug_key", drug_key_col(F.concat_ws(" ", "brand", "generic"))
    )
    return {"bronze_labels": b.count(), "silver_label_sections": write(sections, "silver_label_sections")}


# ---------------------------------------------------------------- gold

def gold(spark: SparkSession) -> dict:
    drugs = spark.read.format("delta").load(table("silver_faers_drugs"))
    reports = spark.read.format("delta").load(table("silver_faers_reports"))
    reactions = spark.read.format("delta").load(table("silver_faers_reactions"))

    # One row per (report, GLP-1 molecule) where that molecule is the primary suspect.
    ps = (
        drugs.filter("primary_suspect AND drug_key IS NOT NULL")
        .groupBy("safetyreportid", "drug_key")
        .agg(F.max(F.col("compounded").cast("int")).cast("boolean").alias("compounded"),
             F.first("medicinal_product").alias("medicinal_product"))
    )
    report_drug = ps.join(reports, "safetyreportid").select(
        "safetyreportid", "drug_key", "compounded", "medicinal_product", "receive_date",
        F.year("receive_date").alias("year"), "serious", "death", "hospitalization", "country", "sex", "age",
    )
    n_report_drug = write(report_drug, "gold_faers_report_drug")

    report_reaction = report_drug.select("safetyreportid", "drug_key", "compounded", "year", "serious", "death") \
        .join(reactions, "safetyreportid")
    n_rr = write(report_reaction, "gold_faers_report_reaction")

    trials = spark.read.format("delta").load(table("silver_trials"))
    trial_docs = trials.select(
        F.concat(F.lit("trial:"), "nct_id").alias("doc_id"),
        F.lit("trial").alias("source"),
        F.col("nct_id").alias("record_id"),
        "drug_keys",
        F.col("title"),
        F.concat_ws(
            "\n",
            F.concat(F.lit("NCT ID: "), "nct_id"),
            F.concat(F.lit("Title: "), "title"),
            F.concat(F.lit("Official title: "), F.coalesce("official_title", F.lit(""))),
            F.concat(F.lit("Status: "), "status", F.lit(" | Phase: "), F.coalesce("phases", F.lit("NA")),
                     F.lit(" | Type: "), "study_type"),
            F.concat(F.lit("Conditions: "), F.array_join("conditions", "; ")),
            F.concat(F.lit("Interventions: "), F.array_join("interventions", "; ")),
            F.concat(F.lit("Primary outcomes: "), F.array_join("primary_outcomes", "; ")),
            F.concat(F.lit("Sponsor: "), F.coalesce("lead_sponsor", F.lit(""))),
            F.coalesce("brief_summary", F.lit("")),
        ).alias("text"),
    )
    labels = spark.read.format("delta").load(table("silver_label_sections"))
    label_docs = labels.select(
        F.concat(F.lit("label:"), "set_id", F.lit(":"), "section").alias("doc_id"),
        F.lit("label").alias("source"),
        F.col("set_id").alias("record_id"),
        F.array("drug_key").alias("drug_keys"),
        F.concat_ws(" ", "brand", F.lit("label"), F.regexp_replace("section", "_", " ")).alias("title"),
        "text",
    )
    docs = trial_docs.unionByName(label_docs)
    n_docs = write(docs, "gold_documents")

    config.EXPORT.mkdir(parents=True, exist_ok=True)
    for name in ["gold_faers_report_drug", "gold_faers_report_reaction", "gold_documents",
                 "silver_trials", "silver_label_sections"]:
        spark.read.format("delta").load(table(name)).toPandas().to_parquet(config.EXPORT / f"{name}.parquet")
    return {"gold_faers_report_drug": n_report_drug, "gold_faers_report_reaction": n_rr, "gold_documents": n_docs}


def run() -> dict:
    t0 = time.time()
    spark = get_spark()
    counts: dict = {}
    counts.update(bronze(spark))
    counts.update(silver_faers(spark))
    counts.update(silver_trials(spark))
    counts.update(silver_labels(spark))
    counts.update(gold(spark))
    counts["seconds"] = round(time.time() - t0, 1)
    out = config.DATA / "reports"
    out.mkdir(parents=True, exist_ok=True)
    Path(out / "pipeline_counts.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2))
    return counts


if __name__ == "__main__":
    run()
