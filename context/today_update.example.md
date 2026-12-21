# Cập nhật họp mẫu (Copy thành context/today_update.md trước mỗi buổi họp)
- Dự án: Data Pipeline Migration (Postgres -> BigQuery)
- Vai trò của tôi: Data Engineer phụ trách luồng ETL
- Đã xong: Ingestion từ Postgres sang BigQuery (chạy ổn định 3 ngày, 0 lỗi).
- Đang làm: Tối ưu query bước Transform (giảm thời gian chạy từ 45p xuống ~15p), dự kiến xong thứ 5.
- Blocker: Đang chờ team Infra cấp quyền IAM cho Airflow DAG chạy backfill trên production.
