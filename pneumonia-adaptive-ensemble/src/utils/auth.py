import hashlib
import hmac
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone

from src.utils.database import DB_PATH, get_db_connection, init_database

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_]{3,30}$")
EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
PBKDF2_ITERATIONS = 200_000
SESSION_DURATION_DAYS = 7

ROLE_DOCTOR = "doctor"
ROLE_ADMIN = "admin"
VALID_ROLES = (ROLE_DOCTOR, ROLE_ADMIN)
ROLE_LABELS = {
    ROLE_DOCTOR: "Bác sĩ",
    ROLE_ADMIN: "Quản trị viên (Admin)",
}


def _hash_password(password: str, salt_hex: str) -> str:
    """Băm mật khẩu bằng PBKDF2-HMAC-SHA256 kèm salt ngẫu nhiên."""
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        PBKDF2_ITERATIONS,
    )
    return dk.hex()


def ensure_default_admin(db_path: str = DB_PATH) -> None:
    """
    Khởi tạo tài khoản Quản trị viên mặc định (admin / Admin@123) nếu hệ thống chưa có Admin nào.
    """
    init_database(db_path)
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    try:
        has_admin = cursor.execute(
            "SELECT id FROM users WHERE role = 'admin' LIMIT 1"
        ).fetchone()
        if has_admin is not None:
            return

        existing_admin_username = cursor.execute(
            "SELECT id FROM users WHERE LOWER(username) = 'admin'"
        ).fetchone()
        if existing_admin_username is not None:
            cursor.execute(
                "UPDATE users SET role = 'admin' WHERE id = ?",
                (existing_admin_username["id"],),
            )
            conn.commit()
            return

        salt_hex = secrets.token_hex(16)
        pw_hash = _hash_password("Admin@123", salt_hex)
        cursor.execute(
            """
            INSERT INTO users (username, full_name, email, password_hash, salt, role)
            VALUES (?, ?, ?, ?, ?, 'admin')
            """,
            ("admin", "Quản trị viên Hệ thống", "admin@huit.edu.vn", pw_hash, salt_hex),
        )
        conn.commit()
    finally:
        conn.close()


def validate_registration_input(
    username: str,
    full_name: str,
    email: str,
    password: str,
    confirm_password: str | None = None,
) -> tuple[bool, list[str]]:
    """
    FR1: Kiểm tra tính hợp lệ dữ liệu đầu vào khi đăng ký tài khoản
    (tên đăng nhập, họ tên, email, mật khẩu).
    """
    errors: list[str] = []

    u = (username or "").strip()
    fn = (full_name or "").strip()
    em = (email or "").strip()
    pw = password or ""

    if not u:
        errors.append("Vui lòng nhập tên đăng nhập.")
    elif not USERNAME_PATTERN.match(u):
        errors.append(
            "Tên đăng nhập phải từ 3–30 ký tự và chỉ gồm chữ cái không dấu, chữ số hoặc dấu gạch dưới (_)."
        )

    if not fn:
        errors.append("Vui lòng nhập họ tên.")
    elif len(fn) < 2 or len(fn) > 100:
        errors.append("Họ tên phải có độ dài từ 2 đến 100 ký tự.")

    if not em:
        errors.append("Vui lòng nhập địa chỉ email.")
    elif not EMAIL_PATTERN.match(em):
        errors.append("Địa chỉ email không đúng định dạng hợp lệ (ví dụ: bacsi@huit.edu.vn).")

    if not pw:
        errors.append("Vui lòng nhập mật khẩu.")
    elif len(pw) < 6:
        errors.append("Mật khẩu phải có ít nhất 6 ký tự.")

    if confirm_password is not None and pw != confirm_password:
        errors.append("Mật khẩu xác nhận không khớp với mật khẩu đã nhập.")

    return (len(errors) == 0), errors


def register_user(
    username: str,
    full_name: str,
    email: str,
    password: str,
    confirm_password: str | None = None,
    role: str = ROLE_DOCTOR,
    db_path: str = DB_PATH,
) -> tuple[bool, str, dict | None]:
    """
    FR1 - Đăng ký tài khoản:
    Mặc định cấp quyền 'doctor' (Bác sĩ) cho tài khoản tự đăng ký.
    Chỉ Quản trị viên mới có thể chỉ định role='admin'.
    """
    ensure_default_admin(db_path)

    target_role = role if role in VALID_ROLES else ROLE_DOCTOR

    is_valid, errors = validate_registration_input(
        username, full_name, email, password, confirm_password
    )
    if not is_valid:
        return False, "\n".join(f"• {err}" for err in errors), None

    u = username.strip()
    fn = full_name.strip()
    em = email.strip().lower()

    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    try:
        existing_user = cursor.execute(
            "SELECT id FROM users WHERE LOWER(username) = LOWER(?)", (u,)
        ).fetchone()
        if existing_user is not None:
            return False, f"Tên đăng nhập '{u}' đã tồn tại. Vui lòng chọn tên đăng nhập khác.", None

        existing_email = cursor.execute(
            "SELECT id FROM users WHERE LOWER(email) = LOWER(?)", (em,)
        ).fetchone()
        if existing_email is not None:
            return False, f"Địa chỉ email '{em}' đã được sử dụng cho một tài khoản khác.", None

        salt_hex = secrets.token_hex(16)
        pw_hash = _hash_password(password, salt_hex)

        cursor.execute(
            """
            INSERT INTO users (username, full_name, email, password_hash, salt, role)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (u, fn, em, pw_hash, salt_hex, target_role),
        )
        user_id = cursor.lastrowid
        conn.commit()

        user_info = {
            "id": user_id,
            "username": u,
            "full_name": fn,
            "email": em,
            "role": target_role,
        }
        role_vi = ROLE_LABELS.get(target_role, target_role)
        return True, f"Đăng ký tài khoản ({role_vi}) thành công!", user_info
    except sqlite3.IntegrityError:
        return False, "Tên đăng nhập hoặc email đã tồn tại trong hệ thống.", None
    finally:
        conn.close()


def create_user_session(user_id: int, db_path: str = DB_PATH) -> str:
    """Tạo token phiên làm việc trong SQLite để duy trì đăng nhập."""
    token = secrets.token_urlsafe(32)
    now_utc = datetime.now(timezone.utc)
    expires_utc = now_utc + timedelta(days=SESSION_DURATION_DAYS)

    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute(
            "DELETE FROM user_sessions WHERE expires_at <= ?",
            (now_utc.isoformat(),),
        )
        cursor.execute(
            """
            INSERT INTO user_sessions (session_token, user_id, created_at, expires_at)
            VALUES (?, ?, ?, ?)
            """,
            (token, int(user_id), now_utc.isoformat(), expires_utc.isoformat()),
        )
        conn.commit()
        return token
    finally:
        conn.close()


def authenticate_user(
    username: str,
    password: str,
    db_path: str = DB_PATH,
) -> tuple[bool, str, dict | None]:
    """
    FR2 - Đăng nhập:
    Xác thực người dùng bằng tên đăng nhập và mật khẩu; trả về thông tin kèm vai trò (role).
    """
    ensure_default_admin(db_path)

    u = (username or "").strip()
    pw = password or ""

    if not u or not pw:
        return False, "Vui lòng nhập đầy đủ tên đăng nhập và mật khẩu.", None

    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    try:
        row = cursor.execute(
            """
            SELECT id, username, full_name, email, password_hash, salt, role
            FROM users
            WHERE LOWER(username) = LOWER(?)
            """,
            (u,),
        ).fetchone()

        if row is None:
            return False, "Tên đăng nhập hoặc mật khẩu không chính xác.", None

        computed_hash = _hash_password(pw, row["salt"])
        if not hmac.compare_digest(computed_hash, row["password_hash"]):
            return False, "Tên đăng nhập hoặc mật khẩu không chính xác.", None
    finally:
        conn.close()

    session_token = create_user_session(row["id"], db_path=db_path)
    user_role = row["role"] if row["role"] in VALID_ROLES else ROLE_DOCTOR
    user_info = {
        "id": row["id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "email": row["email"],
        "role": user_role,
        "session_token": session_token,
    }
    return True, f"Chào mừng {row['full_name']} ({ROLE_LABELS[user_role]})!", user_info


def get_user_by_session(session_token: str, db_path: str = DB_PATH) -> dict | None:
    """
    FR2 - Duy trì phiên làm việc:
    Luôn đọc lại vai trò (role) mới nhất từ bảng users để thay đổi quyền có hiệu lực ngay lập tức.
    """
    if not session_token:
        return None

    ensure_default_admin(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()

    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    try:
        row = cursor.execute(
            """
            SELECT u.id, u.username, u.full_name, u.email, u.role, s.session_token, s.expires_at
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.session_token = ?
            """,
            (session_token,),
        ).fetchone()

        if row is None:
            return None

        if row["expires_at"] <= now_iso:
            cursor.execute(
                "DELETE FROM user_sessions WHERE session_token = ?", (session_token,)
            )
            conn.commit()
            return None

        user_role = row["role"] if row["role"] in VALID_ROLES else ROLE_DOCTOR
        return {
            "id": row["id"],
            "username": row["username"],
            "full_name": row["full_name"],
            "email": row["email"],
            "role": user_role,
            "session_token": row["session_token"],
        }
    finally:
        conn.close()


def logout_session(session_token: str | None, db_path: str = DB_PATH) -> None:
    """FR2 - Đăng xuất: Hủy phiên làm việc hiện tại trong cơ sở dữ liệu."""
    if not session_token:
        return
    init_database(db_path)
    conn = get_db_connection(db_path)
    try:
        conn.execute(
            "DELETE FROM user_sessions WHERE session_token = ?", (session_token,)
        )
        conn.commit()
    finally:
        conn.close()


# ==============================================================================
# RBAC MANAGEMENT FUNCTIONS (CHỈ DÀNH CHO ADMIN)
# ==============================================================================
def list_all_users(db_path: str = DB_PATH) -> list[dict]:
    """Liệt kê toàn bộ người dùng kèm số lượt chẩn đoán đã thực hiện."""
    ensure_default_admin(db_path)
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT u.id, u.username, u.full_name, u.email, u.role, u.created_at,
                   COUNT(d.id) AS diagnosis_count
            FROM users u
            LEFT JOIN diagnoses d ON d.user_id = u.id
            GROUP BY u.id
            ORDER BY CASE WHEN u.role = 'admin' THEN 0 ELSE 1 END, u.id ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def update_user_role(
    actor_user: dict,
    target_user_id: int,
    new_role: str,
    db_path: str = DB_PATH,
) -> tuple[bool, str]:
    """Cập nhật vai trò người dùng ('doctor' <-> 'admin'), chỉ Admin mới được phép."""
    if not actor_user or actor_user.get("role") != ROLE_ADMIN:
        return False, "Từ chối truy cập: Chỉ Quản trị viên (Admin) mới có quyền phân quyền."

    if new_role not in VALID_ROLES:
        return False, f"Vai trò không hợp lệ: {new_role}."

    if int(actor_user["id"]) == int(target_user_id) and new_role != ROLE_ADMIN:
        return False, "Không thể tự hạ quyền Admin của chính tài khoản đang đăng nhập."

    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    try:
        target = cursor.execute(
            "SELECT id, username, full_name, role FROM users WHERE id = ?",
            (int(target_user_id),),
        ).fetchone()
        if target is None:
            return False, "Không tìm thấy tài khoản người dùng."

        cursor.execute(
            "UPDATE users SET role = ? WHERE id = ?",
            (new_role, int(target_user_id)),
        )
        conn.commit()
        return (
            True,
            f"Đã cập nhật quyền cho '{target['username']}' thành {ROLE_LABELS[new_role]}.",
        )
    finally:
        conn.close()


def delete_user_account(
    actor_user: dict,
    target_user_id: int,
    db_path: str = DB_PATH,
) -> tuple[bool, str]:
    """Xóa tài khoản người dùng (Admin không thể tự xóa chính mình)."""
    if not actor_user or actor_user.get("role") != ROLE_ADMIN:
        return False, "Từ chối truy cập: Chỉ Quản trị viên (Admin) mới có quyền xóa tài khoản."

    if int(actor_user["id"]) == int(target_user_id):
        return False, "Không thể tự xóa tài khoản Admin đang đăng nhập."

    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    try:
        target = cursor.execute(
            "SELECT id, username FROM users WHERE id = ?", (int(target_user_id),)
        ).fetchone()
        if target is None:
            return False, "Tài khoản không tồn tại."

        cursor.execute("DELETE FROM users WHERE id = ?", (int(target_user_id),))
        conn.commit()
        return True, f"Đã xóa tài khoản '{target['username']}' và thu hồi mọi phiên hoạt động."
    finally:
        conn.close()
