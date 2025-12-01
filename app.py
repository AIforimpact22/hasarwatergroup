import os
from datetime import date, datetime, time, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine


st.set_page_config(
    page_title="Water Quality Dashboard",
    page_icon="💧",
    layout="wide",
)

def get_database_url() -> str:
    """
    Resolve the database URL, preferring Streamlit secrets and then an env var.
    Stops the app if nothing is configured.
    """
    if "DATABASE_URL" in st.secrets:
        return st.secrets["DATABASE_URL"]
    env_url = os.getenv("DATABASE_URL")
    if env_url:
        return env_url
    st.error(
        "Database URL not configured. Add DATABASE_URL to .streamlit/secrets.toml or the environment."
    )
    st.stop()
    return ""  # Unreachable, satisfies type checker.


DATABASE_URL = get_database_url()


@st.cache_resource
def get_engine() -> Engine:
    """Create a single SQLAlchemy engine for the app session."""
    return create_engine(DATABASE_URL, pool_pre_ping=True)


def run_select(query: str, params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    with get_engine().connect() as conn:
        return pd.read_sql(text(query), conn, params=params or {})


def run_execute(query: str, params: Optional[Dict[str, Any]] = None) -> None:
    with get_engine().begin() as conn:
        conn.execute(text(query), params or {})


@st.cache_data(ttl=300)
def load_labs() -> pd.DataFrame:
    return run_select(
        """
        SELECT
            lab_id,
            lab_name,
            org_code,
            contact_person,
            phone,
            email,
            website,
            city,
            country,
            accreditation_no,
            accreditation_body,
            accreditation_valid_to,
            notes
        FROM labs
        ORDER BY lab_name
        """
    )


@st.cache_data(ttl=300)
def load_parameters() -> List[str]:
    df = run_select(
        "SELECT DISTINCT parameter FROM water_quality_samples ORDER BY parameter"
    )
    return [p for p in df["parameter"].tolist() if p]


@st.cache_data(ttl=120)
def summary_stats() -> Tuple[int, int, Optional[str]]:
    df = run_select(
        """
        SELECT
            (SELECT COUNT(*) FROM labs) AS labs_count,
            (SELECT COUNT(*) FROM water_quality_samples) AS sample_count,
            (SELECT MAX(sample_datetime) FROM water_quality_samples) AS last_sample
        """
    )
    row = df.iloc[0]
    labs_count = int(row["labs_count"] or 0)
    sample_count = int(row["sample_count"] or 0)
    last_sample = row["last_sample"]
    return sample_count, labs_count, last_sample


def load_samples(
    parameter: Optional[str] = None,
    lab_id: Optional[int] = None,
    start_date_value: Optional[date] = None,
    end_date_value: Optional[date] = None,
    text_search: Optional[str] = None,
    limit: int = 500,
) -> pd.DataFrame:
    filters = []
    params: Dict[str, Any] = {"limit": limit}

    if parameter:
        filters.append("s.parameter = :parameter")
        params["parameter"] = parameter

    if lab_id:
        filters.append("s.lab_id = :lab_id")
        params["lab_id"] = lab_id

    if start_date_value:
        params["start_dt"] = datetime.combine(
            start_date_value, time.min
        ).isoformat(timespec="seconds")
        filters.append("s.sample_datetime >= :start_dt")

    if end_date_value:
        params["end_dt"] = datetime.combine(
            end_date_value, time.max
        ).isoformat(timespec="seconds")
        filters.append("s.sample_datetime <= :end_dt")

    if text_search:
        filters.append(
            "(s.location_name ILIKE :search OR s.notes ILIKE :search OR s.method ILIKE :search)"
        )
        params["search"] = f"%{text_search}%"

    where_clause = f"WHERE {' AND '.join(filters)}" if filters else ""

    return run_select(
        f"""
        SELECT
            s.sample_id,
            s.location_id,
            s.location_name,
            s.latitude,
            s.longitude,
            s.google_maps_url,
            s.sample_datetime,
            s.parameter,
            s.value,
            s.unit,
            s.detection_limit,
            s.method,
            s.qa_flag,
            s.analyst,
            COALESCE(l.lab_name, s.lab_name) AS lab_name_display,
            s.notes
        FROM water_quality_samples AS s
        LEFT JOIN labs AS l ON l.lab_id = s.lab_id
        {where_clause}
        ORDER BY s.sample_datetime DESC
        LIMIT :limit
        """,
        params=params,
    )


def display_metrics() -> None:
    sample_count, labs_count, last_sample = summary_stats()
    col1, col2, col3 = st.columns(3)
    col1.metric("Samples", f"{sample_count:,}")
    col2.metric("Labs", f"{labs_count:,}")
    col3.metric("Latest Sample", last_sample or "—")


def render_samples_section() -> None:
    st.subheader("Water Quality Samples")
    params_list = load_parameters()
    labs_df = load_labs()

    with st.expander("Filter samples", expanded=True):
        col1, col2, col3 = st.columns(3)
        parameter = col1.selectbox(
            "Parameter", options=["(all)"] + params_list, index=0
        )
        lab_option = col2.selectbox(
            "Lab",
            options=["(all)"] + labs_df["lab_name"].tolist(),
            index=0,
        )
        selected_lab_id = (
            int(labs_df.loc[labs_df["lab_name"] == lab_option, "lab_id"].values[0])
            if lab_option != "(all)" and not labs_df.empty
            else None
        )

        start_date_value = col1.date_input("Start date", value=None)
        end_date_value = col2.date_input("End date", value=None)
        text_search = col3.text_input("Search text (location, notes, method)")
        limit = int(col3.number_input("Row limit", min_value=50, max_value=5000, value=500, step=50))

    samples_df = load_samples(
        parameter=None if parameter == "(all)" else parameter,
        lab_id=selected_lab_id,
        start_date_value=start_date_value,
        end_date_value=end_date_value,
        text_search=text_search or None,
        limit=limit,
    )

    if samples_df.empty:
        st.info("No samples match the current filters.")
        return

    st.dataframe(samples_df, width="stretch", hide_index=True)

    csv = samples_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered data (CSV)",
        data=csv,
        file_name="water_quality_samples.csv",
        mime="text/csv",
    )

    mappable = samples_df.dropna(subset=["latitude", "longitude"])
    if not mappable.empty:
        st.markdown("Map of sample locations")
        st.map(
            mappable.rename(columns={"latitude": "lat", "longitude": "lon"})[
                ["lat", "lon", "location_name"]
            ]
        )


def render_labs_section() -> None:
    st.subheader("Labs")
    labs_df = load_labs()
    if labs_df.empty:
        st.info("No labs yet.")
        return

    st.dataframe(labs_df, width="stretch", hide_index=True)


def _maybe_float(val: str) -> Optional[float]:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _maybe_text(val: str) -> Optional[str]:
    clean = val.strip()
    return clean if clean else None


def render_add_lab_form() -> None:
    st.markdown("### Add a lab")
    with st.form("add_lab"):
        lab_name = st.text_input("Lab name *")
        contact_person = st.text_input("Contact person")
        phone = st.text_input("Phone")
        email = st.text_input("Email")
        website = st.text_input("Website")
        city = st.text_input("City")
        country = st.text_input("Country")
        accreditation_no = st.text_input("Accreditation number")
        accreditation_body = st.text_input("Accreditation body")
        accreditation_valid_to = st.date_input("Accreditation valid to", value=None)
        notes = st.text_area("Notes", height=80)

        submitted = st.form_submit_button("Save lab")

    if submitted:
        if not lab_name.strip():
            st.error("Lab name is required.")
            return

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        params = {
            "lab_name": lab_name.strip(),
            "org_code": None,
            "contact_person": _maybe_text(contact_person),
            "phone": _maybe_text(phone),
            "email": _maybe_text(email),
            "website": _maybe_text(website),
            "address_line1": None,
            "address_line2": None,
            "city": _maybe_text(city),
            "state_province": None,
            "postal_code": None,
            "country": _maybe_text(country),
            "accreditation_no": _maybe_text(accreditation_no),
            "accreditation_body": _maybe_text(accreditation_body),
            "accreditation_valid_to": accreditation_valid_to.isoformat()
            if accreditation_valid_to
            else None,
            "notes": _maybe_text(notes),
            "created_at": now,
            "updated_at": now,
        }

        run_execute(
            """
            INSERT INTO labs (
                lab_name, org_code, contact_person, phone, email, website,
                address_line1, address_line2, city, state_province, postal_code, country,
                accreditation_no, accreditation_body, accreditation_valid_to, notes,
                created_at, updated_at
            )
            VALUES (
                :lab_name, :org_code, :contact_person, :phone, :email, :website,
                :address_line1, :address_line2, :city, :state_province, :postal_code, :country,
                :accreditation_no, :accreditation_body, :accreditation_valid_to, :notes,
                :created_at, :updated_at
            )
            """,
            params=params,
        )
        st.success(f"Saved lab '{lab_name}'.")
        st.cache_data.clear()


def render_add_sample_form() -> None:
    st.markdown("### Add a sample")
    labs_df = load_labs()
    lab_options = [("None", None)] + [
        (f"{row.lab_name} (ID {row.lab_id})", int(row.lab_id))
        for _, row in labs_df.iterrows()
    ]

    with st.form("add_sample"):
        location_id = st.text_input("Location ID")
        location_name = st.text_input("Location name *")
        latitude_str, longitude_str = st.columns(2)
        latitude = latitude_str.text_input("Latitude (optional)")
        longitude = longitude_str.text_input("Longitude (optional)")
        google_maps_url = st.text_input("Google Maps URL")

        parameter = st.text_input(
            "Parameter *",
            placeholder="e.g. pH, turbidity",
        )
        value_str, unit_col = st.columns(2)
        value_input = value_str.text_input("Measured value *", placeholder="e.g. 7.2")
        unit = unit_col.text_input("Unit", placeholder="e.g. NTU, mg/L")

        detection_limit = st.text_input("Detection limit (optional)")
        method = st.text_input("Method (optional)")
        qa_flag = st.text_input("QA/QC flag (optional)")
        analyst = st.text_input("Analyst (optional)")

        lab_choice = st.selectbox(
            "Linked lab",
            options=lab_options,
            format_func=lambda opt: opt[0],
        )
        lab_name_text = st.text_input(
            "Lab name (denormalized, stored on sample)",
            value="" if lab_choice[1] is None else lab_choice[0].split(" (ID")[0],
        )

        col_date, col_time = st.columns(2)
        sample_date = col_date.date_input("Sample date *", value=date.today())
        sample_time = col_time.time_input("Sample time *", value=datetime.now(timezone.utc).time())

        notes = st.text_area("Notes", height=80)
        submitted = st.form_submit_button("Save sample")

    if submitted:
        errors = []
        if not location_name.strip():
            errors.append("Location name is required.")
        if not parameter.strip():
            errors.append("Parameter is required.")

        value = _maybe_float(value_input)
        if value is None:
            errors.append("Measured value must be a number.")

        if errors:
            for err in errors:
                st.error(err)
            return

        sample_dt = datetime.combine(sample_date, sample_time).isoformat(timespec="seconds")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")

        params = {
            "location_id": _maybe_text(location_id),
            "location_name": location_name.strip(),
            "latitude": _maybe_float(latitude),
            "longitude": _maybe_float(longitude),
            "google_maps_url": _maybe_text(google_maps_url),
            "sample_datetime": sample_dt,
            "parameter": parameter.strip(),
            "value": value,
            "unit": _maybe_text(unit),
            "detection_limit": _maybe_float(detection_limit),
            "method": _maybe_text(method),
            "qa_flag": _maybe_text(qa_flag),
            "lab_id": lab_choice[1],
            "lab_name": _maybe_text(lab_name_text),
            "analyst": _maybe_text(analyst),
            "notes": _maybe_text(notes),
            "created_at": now,
            "updated_at": now,
        }

        run_execute(
            """
            INSERT INTO water_quality_samples (
                location_id, location_name, latitude, longitude, google_maps_url,
                sample_datetime, parameter, value, unit, detection_limit, method,
                qa_flag, lab_id, lab_name, analyst, notes, created_at, updated_at
            )
            VALUES (
                :location_id, :location_name, :latitude, :longitude, :google_maps_url,
                :sample_datetime, :parameter, :value, :unit, :detection_limit, :method,
                :qa_flag, :lab_id, :lab_name, :analyst, :notes, :created_at, :updated_at
            )
            """,
            params=params,
        )
        st.success("Sample saved.")
        st.cache_data.clear()


def main() -> None:
    st.title("Water Quality & Labs")
    st.caption("Connected to Neon PostgreSQL. Override with env var `DATABASE_URL` if needed.")

    display_metrics()

    tab_samples, tab_labs, tab_admin = st.tabs(["Samples", "Labs", "Data entry"])

    with tab_samples:
        render_samples_section()

    with tab_labs:
        render_labs_section()

    with tab_admin:
        render_add_sample_form()
        st.divider()
        render_add_lab_form()


if __name__ == "__main__":
    main()
