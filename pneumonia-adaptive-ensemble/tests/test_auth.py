import os
import sys
import tempfile
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.utils.auth import (
    ROLE_ADMIN,
    ROLE_DOCTOR,
    authenticate_user,
    delete_user_account,
    ensure_default_admin,
    get_user_by_session,
    list_all_users,
    logout_session,
    register_user,
    update_user_role,
)
from src.utils.database import get_db_connection, init_database, log_diagnosis


class TestFR1FR2AndRBAC(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_clinical.sqlite")
        init_database(self.db_path)
        ensure_default_admin(self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_fr1_register_valid_default_doctor_role_and_duplicates(self):
        ok, msg, user = register_user(
            "bacsi_khang",
            "Nguyễn Gia Khang",
            "khang@huit.edu.vn",
            "MatKhau123",
            "MatKhau123",
            db_path=self.db_path,
        )
        self.assertTrue(ok, msg)
        self.assertIsNotNone(user)
        self.assertEqual(user["username"], "bacsi_khang")
        self.assertEqual(user["role"], ROLE_DOCTOR)

        # Kiểm tra trùng tên đăng nhập (không phân biệt hoa/thường)
        ok_dup_user, msg_dup_user, _ = register_user(
            "BACSI_KHANG",
            "Người Khác",
            "other@huit.edu.vn",
            "MatKhau123",
            "MatKhau123",
            db_path=self.db_path,
        )
        self.assertFalse(ok_dup_user)
        self.assertIn("đã tồn tại", msg_dup_user)

        # Kiểm tra trùng email
        ok_dup_email, msg_dup_email, _ = register_user(
            "bacsi_tam",
            "Phan Minh Tâm",
            "KHANG@huit.edu.vn",
            "MatKhau123",
            "MatKhau123",
            db_path=self.db_path,
        )
        self.assertFalse(ok_dup_email)
        self.assertIn("email", msg_dup_email.lower())

    def test_fr1_validation_errors(self):
        ok, msg, _ = register_user(
            "a!",
            "A",
            "invalid-email",
            "123",
            "456",
            db_path=self.db_path,
        )
        self.assertFalse(ok)
        self.assertIn("Tên đăng nhập", msg)
        self.assertIn("Họ tên", msg)
        self.assertIn("email", msg)
        self.assertIn("6 ký tự", msg)
        self.assertIn("không khớp", msg)

    def test_fr2_login_session_persistence_and_logout(self):
        register_user(
            "bacsi_hieu",
            "Trịnh Minh Hiếu",
            "hieu@huit.edu.vn",
            "SecretPass99",
            "SecretPass99",
            db_path=self.db_path,
        )

        # Sai mật khẩu
        ok_bad, _, _ = authenticate_user("bacsi_hieu", "WrongPass", db_path=self.db_path)
        self.assertFalse(ok_bad)

        # Đăng nhập đúng
        ok_login, _, session_user = authenticate_user(
            "bacsi_hieu", "SecretPass99", db_path=self.db_path
        )
        self.assertTrue(ok_login)
        self.assertEqual(session_user["role"], ROLE_DOCTOR)
        token = session_user["session_token"]

        # Duy trì phiên làm việc qua token
        restored = get_user_by_session(token, db_path=self.db_path)
        self.assertIsNotNone(restored)
        self.assertEqual(restored["username"], "bacsi_hieu")
        self.assertEqual(restored["role"], ROLE_DOCTOR)

        # Ghi nhận chẩn đoán gắn với user_id
        diag_id = log_diagnosis(
            "CXR_001",
            "Tri-Model Ensemble",
            0.91,
            "PNEUMONIA",
            0.5,
            user_id=restored["id"],
            db_path=self.db_path,
        )
        self.assertGreater(diag_id, 0)

        # Đăng xuất -> hủy phiên
        logout_session(token, db_path=self.db_path)
        self.assertIsNone(get_user_by_session(token, db_path=self.db_path))

    def test_rbac_admin_and_doctor_permissions(self):
        # Đăng nhập Admin mặc định
        ok_adm, _, admin_user = authenticate_user("admin", "Admin@123", db_path=self.db_path)
        self.assertTrue(ok_adm)
        self.assertEqual(admin_user["role"], ROLE_ADMIN)

        # Tạo tài khoản Bác sĩ
        _, _, doc_user = register_user(
            "dr_tuan",
            "BS. Trần Minh Tuấn",
            "tuan@huit.edu.vn",
            "Doctor123",
            "Doctor123",
            db_path=self.db_path,
        )
        _, _, doc_session = authenticate_user("dr_tuan", "Doctor123", db_path=self.db_path)

        # Bác sĩ KHÔNG được tự nâng quyền hoặc xóa tài khoản khác
        ok_forbid, _ = update_user_role(
            doc_session, doc_user["id"], ROLE_ADMIN, db_path=self.db_path
        )
        self.assertFalse(ok_forbid)
        ok_forbid_del, _ = delete_user_account(
            doc_session, admin_user["id"], db_path=self.db_path
        )
        self.assertFalse(ok_forbid_del)

        # Admin KHÔNG được tự hạ quyền hoặc tự xóa chính mình
        ok_self_demote, _ = update_user_role(
            admin_user, admin_user["id"], ROLE_DOCTOR, db_path=self.db_path
        )
        self.assertFalse(ok_self_demote)
        ok_self_del, _ = delete_user_account(
            admin_user, admin_user["id"], db_path=self.db_path
        )
        self.assertFalse(ok_self_del)

        # Admin nâng quyền cho dr_tuan -> phiên của dr_tuan lập tức phản ánh quyền Admin
        ok_promote, _ = update_user_role(
            admin_user, doc_user["id"], ROLE_ADMIN, db_path=self.db_path
        )
        self.assertTrue(ok_promote)
        refreshed_doc = get_user_by_session(
            doc_session["session_token"], db_path=self.db_path
        )
        self.assertEqual(refreshed_doc["role"], ROLE_ADMIN)

        # Admin hạ lại về Bác sĩ rồi xóa tài khoản -> thu hồi phiên ngay lập tức
        ok_demote, _ = update_user_role(
            admin_user, doc_user["id"], ROLE_DOCTOR, db_path=self.db_path
        )
        self.assertTrue(ok_demote)
        ok_del, _ = delete_user_account(
            admin_user, doc_user["id"], db_path=self.db_path
        )
        self.assertTrue(ok_del)
        self.assertIsNone(
            get_user_by_session(doc_session["session_token"], db_path=self.db_path)
        )
        self.assertEqual(len(list_all_users(self.db_path)), 1)


if __name__ == "__main__":
    unittest.main()
