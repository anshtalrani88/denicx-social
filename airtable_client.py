import os
from typing import Any, Dict, List, Optional

import requests
from requests import HTTPError


def _chunks(items: List[Dict[str, Any]], chunk_size: int) -> List[List[Dict[str, Any]]]:
    if chunk_size <= 0:
        return [items]
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


class AirtableClient:
    def __init__(
        self,
        *,
        token: Optional[str] = None,
        base_id: Optional[str] = None,
        timeout: int = 30,
    ) -> None:
        self.token = token or os.getenv("AIRTABLE_TOKEN", "")
        self.base_id = base_id or os.getenv("AIRTABLE_BASE_ID", "")
        self.timeout = timeout

        if not self.token:
            raise RuntimeError("AIRTABLE_TOKEN is not set")
        if not self.base_id:
            raise RuntimeError("AIRTABLE_BASE_ID is not set")

        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            }
        )

    def _url(self, path: str) -> str:
        return f"https://api.airtable.com{path}"

    def list_tables(self) -> Dict[str, Any]:
        url = self._url(f"/v0/meta/bases/{self.base_id}/tables")
        resp = self._session.get(url, timeout=self.timeout)
        try:
            resp.raise_for_status()
        except HTTPError as exc:
            raise RuntimeError(f"Airtable list_tables failed ({resp.status_code}): {resp.text}") from exc
        return resp.json()

    def get_table_schema(self, table_id: str) -> Dict[str, Any]:
        url = self._url(f"/v0/meta/bases/{self.base_id}/tables/{table_id}")
        resp = self._session.get(url, timeout=self.timeout)
        try:
            resp.raise_for_status()
        except HTTPError as exc:
            raise RuntimeError(
                f"Airtable get_table_schema failed ({resp.status_code}) for table_id '{table_id}': {resp.text}"
            ) from exc
        return resp.json() or {}

    def create_field(self, table_id: str, field: Dict[str, Any]) -> Dict[str, Any]:
        url = self._url(f"/v0/meta/bases/{self.base_id}/tables/{table_id}/fields")
        resp = self._session.post(url, json=field, timeout=self.timeout)
        try:
            resp.raise_for_status()
        except HTTPError as exc:
            raise RuntimeError(
                f"Airtable create_field failed ({resp.status_code}) for table_id '{table_id}': {resp.text}"
            ) from exc
        return resp.json() or {}

    def list_records(
        self,
        table: str,
        *,
        fields: Optional[List[str]] = None,
        page_size: int = 100,
        max_records: int = 1000,
        filter_by_formula: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        offset: Optional[str] = None

        while True:
            params: Dict[str, Any] = {
                "pageSize": page_size,
            }
            if fields:
                params["fields[]"] = fields
            if offset:
                params["offset"] = offset
            if max_records:
                params["maxRecords"] = max_records
            if filter_by_formula:
                params["filterByFormula"] = filter_by_formula

            url = self._url(f"/v0/{self.base_id}/{table}")
            resp = self._session.get(url, params=params, timeout=self.timeout)
            try:
                resp.raise_for_status()
            except HTTPError as exc:
                raise RuntimeError(f"Airtable list_records failed ({resp.status_code}) for table '{table}': {resp.text}") from exc
            payload = resp.json()

            records.extend(payload.get("records", []))
            offset = payload.get("offset")
            if not offset:
                break
            if max_records and len(records) >= max_records:
                break

        return records

    def get_record(self, table: str, record_id: str) -> Dict[str, Any]:
        url = self._url(f"/v0/{self.base_id}/{table}/{record_id}")
        resp = self._session.get(url, timeout=self.timeout)
        try:
            resp.raise_for_status()
        except HTTPError as exc:
            raise RuntimeError(
                f"Airtable get_record failed ({resp.status_code}) for table '{table}', record '{record_id}': {resp.text}"
            ) from exc
        return resp.json()

    def create_records(self, table: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        url = self._url(f"/v0/{self.base_id}/{table}")
        created: List[Dict[str, Any]] = []
        # Airtable API supports up to 10 records per request
        for batch in _chunks(records, 10):
            resp = self._session.post(url, json={"records": batch}, timeout=self.timeout)
            try:
                resp.raise_for_status()
            except HTTPError as exc:
                raise RuntimeError(
                    f"Airtable create_records failed ({resp.status_code}) for table '{table}': {resp.text}"
                ) from exc
            payload = resp.json() or {}
            created.extend(payload.get("records", []))
        return {"records": created}

    def update_records(self, table: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        url = self._url(f"/v0/{self.base_id}/{table}")
        updated: List[Dict[str, Any]] = []
        for batch in _chunks(records, 10):
            resp = self._session.patch(url, json={"records": batch}, timeout=self.timeout)
            try:
                resp.raise_for_status()
            except HTTPError as exc:
                raise RuntimeError(
                    f"Airtable update_records failed ({resp.status_code}) for table '{table}': {resp.text}"
                ) from exc
            payload = resp.json() or {}
            updated.extend(payload.get("records", []))
        return {"records": updated}

    def update_record(self, table: str, record_id: str, fields: Dict[str, Any]) -> Dict[str, Any]:
        payload = {"id": record_id, "fields": fields}
        updated = self.update_records(table, [payload])
        records = updated.get("records") or []
        return records[0] if records else {}

    def delete_records(self, table: str, record_ids: List[str]) -> Dict[str, Any]:
        url = self._url(f"/v0/{self.base_id}/{table}")
        deleted: List[Dict[str, Any]] = []
        cleaned = [rid for rid in record_ids if isinstance(rid, str) and rid.strip()]
        for batch in [cleaned[i : i + 10] for i in range(0, len(cleaned), 10)]:
            params: List[tuple[str, str]] = [("records[]", rid) for rid in batch]
            resp = self._session.delete(url, params=params, timeout=self.timeout)
            try:
                resp.raise_for_status()
            except HTTPError as exc:
                raise RuntimeError(
                    f"Airtable delete_records failed ({resp.status_code}) for table '{table}': {resp.text}"
                ) from exc
            payload = resp.json() or {}
            deleted.extend(payload.get("records", []))
        return {"records": deleted}
