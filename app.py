import base64
import datetime
import math
import cv2
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, Response
import db
import face_engine

app = Flask(__name__)
app.secret_key = "smart_attendance_secret_key"

def rgb_to_b64(rgb_img) -> str:
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr)
    return base64.b64encode(buf.tobytes()).decode("utf-8") if ok else ""

def decode_b64_image(data_url: str) -> bytes:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    return base64.b64decode(data_url)

def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in meters between two GPS coordinates."""
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

@app.route("/")
def home():
    return redirect(url_for("student_panel"))

# ==============================================================================
# 1. STUDENT PANEL
# ==============================================================================
@app.route("/student")
def student_panel():
    active_sessions = db.fetch_all(
        """SELECT s.id AS session_id, s.class_id, s.subject_id, s.teacher_id, s.attendance_date,
                  s.latitude, s.longitude, COALESCE(s.radius_meters, 100) AS radius_meters,
                  c.class_name, d.name AS dept, sm.name AS sem, dv.name AS div_name,
                  sub.subject_name, t.full_name AS teacher_name
           FROM attendance_sessions s
           JOIN classes c ON s.class_id = c.id
           JOIN departments d ON c.department_id = d.id
           JOIN semesters sm ON c.semester_id = sm.id
           JOIN divisions dv ON c.division_id = dv.id
           JOIN subjects sub ON s.subject_id = sub.id
           JOIN teachers t ON s.teacher_id = t.id
           WHERE s.status = 'Active'
           ORDER BY s.started_at DESC"""
    )
    depts = db.fetch_all("SELECT id, name FROM departments ORDER BY name")
    sems = db.fetch_all("SELECT id, name FROM semesters ORDER BY name")
    divs = db.fetch_all("SELECT id, name FROM divisions ORDER BY name")
    classes = db.fetch_all("SELECT id, class_name, department_id, semester_id, division_id FROM classes ORDER BY class_name")
    return render_template(
        "student.html",
        active_page="student",
        active_sessions=active_sessions,
        depts=depts,
        sems=sems,
        divs=divs,
        classes=classes,
    )

@app.route("/api/class_students/<int:class_id>")
def api_class_students(class_id):
    students = db.fetch_all(
        "SELECT id, full_name, enrollment_no FROM students WHERE class_id=%s ORDER BY enrollment_no",
        (class_id,),
    )
    return jsonify(students)

@app.route("/api/check_attendance/<int:session_id>/<int:student_id>")
def api_check_attendance(session_id, student_id):
    sess = db.fetch_one("SELECT class_id, subject_id, attendance_date FROM attendance_sessions WHERE id=%s", (session_id,))
    if not sess:
        return jsonify({"marked": False})
    rec = db.fetch_one(
        """SELECT status, confidence FROM attendance
           WHERE student_id=%s AND class_id=%s AND subject_id=%s AND attendance_date=%s""",
        (student_id, sess["class_id"], sess["subject_id"], sess["attendance_date"]),
    )
    if rec and rec["status"] == "Present":
        return jsonify({"marked": True, "confidence": float(rec["confidence"])})
    return jsonify({"marked": False})

@app.route("/api/verify_attendance", methods=["POST"])
def api_verify_attendance():
    session_id = request.form.get("session_id")
    student_id = request.form.get("student_id")
    b64_img = request.form.get("captured_image")
    up_file = request.files.get("uploaded_image")
    stu_lat = request.form.get("student_lat")
    stu_lon = request.form.get("student_lon")

    if not session_id or not student_id:
        return jsonify({"ok": False, "msg": "Please select an active session and your name."})

    sess = db.fetch_one("SELECT * FROM attendance_sessions WHERE id=%s AND status='Active'", (session_id,))
    stu = db.fetch_one("SELECT * FROM students WHERE id=%s", (student_id,))
    if not sess or not stu:
        return jsonify({"ok": False, "msg": "Session is closed or student not found."})

    # --- 100m Geofence Range Verification ---
    dist_text = ""
    if sess.get("latitude") is not None and sess.get("longitude") is not None:
        if not stu_lat or not stu_lon:
            return jsonify({
                "ok": False,
                "msg": "GPS location is required. Please allow location access and click 'Refresh GPS Location'."
            })
        try:
            distance_m = haversine_meters(
                float(sess["latitude"]), float(sess["longitude"]),
                float(stu_lat), float(stu_lon)
            )
            max_radius = float(sess.get("radius_meters") or 100)
        except ValueError:
            return jsonify({"ok": False, "msg": "Invalid GPS coordinates received. Please refresh your location."})

        if distance_m > max_radius:
            return jsonify({
                "ok": False,
                "msg": f"Out of Range! You are {distance_m:.1f}m away from the classroom (allowed range: {int(max_radius)}m). Attendance NOT marked."
            })
        dist_text = f" | Distance: {distance_m:.1f}m (Within {int(max_radius)}m)"

    img_bytes = None
    if up_file and up_file.filename:
        img_bytes = up_file.read()
    elif b64_img:
        img_bytes = decode_b64_image(b64_img)

    if not img_bytes:
        return jsonify({"ok": False, "msg": "Please capture a live photo or upload an image first."})

    matched, accuracy, annotated_rgb, msg = face_engine.verify_single_student(
        img_bytes, stu["face_embedding"], min_accuracy=80.0
    )
    annotated_b64 = rgb_to_b64(annotated_rgb)

    if matched and accuracy >= 80.0:
        db.execute(
            """INSERT INTO attendance
               (student_id, class_id, subject_id, teacher_id, attendance_date, status, confidence, verified_manually)
               VALUES (%s, %s, %s, %s, %s, 'Present', %s, 0)
               ON DUPLICATE KEY UPDATE
                 status='Present', confidence=VALUES(confidence), verified_manually=0""",
            (stu["id"], sess["class_id"], sess["subject_id"], sess["teacher_id"], sess["attendance_date"], accuracy),
        )
        return jsonify({
            "ok": True,
            "msg": f"Attendance marked Present for {stu['full_name']} ({stu['enrollment_no']}) — {accuracy:.1f}% accuracy{dist_text}!",
            "image": annotated_b64,
        })

    return jsonify({"ok": False, "msg": msg, "image": annotated_b64})

@app.route("/api/register_student", methods=["POST"])
def api_register_student():
    full_name = request.form.get("full_name", "").strip()
    enrollment_no = request.form.get("enrollment_no", "").strip()
    email = request.form.get("email", "").strip()
    dept_id = request.form.get("department_id")
    sem_id = request.form.get("semester_id")
    div_id = request.form.get("division_id")
    class_id = request.form.get("class_id")

    image_bytes_list = []
    for f in request.files.getlist("reg_files"):
        if f and f.filename:
            image_bytes_list.append(f.read())
    for b64 in request.form.getlist("reg_frames"):
        if b64:
            image_bytes_list.append(decode_b64_image(b64))

    if not (full_name and enrollment_no and email and class_id and image_bytes_list):
        return jsonify({"ok": False, "msg": "Please fill all fields and capture/upload at least one face photo."})

    try:
        emb_json = face_engine.extract_student_embedding(image_bytes_list)
        db.execute(
            """INSERT INTO students
               (full_name, enrollment_no, department_id, semester_id, division_id, class_id, email, face_embedding)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
            (full_name, enrollment_no, dept_id, sem_id, div_id, class_id, email, emb_json),
        )
        return jsonify({"ok": True, "msg": f"Student '{full_name}' ({enrollment_no}) registered successfully!"})
    except Exception as e:
        return jsonify({"ok": False, "msg": f"Registration failed: {e}"})

# ==============================================================================
# 2. TEACHER PANEL
# ==============================================================================
@app.route("/teacher", methods=["GET", "POST"])
def teacher_panel():
    if request.method == "POST" and request.form.get("action") == "login":
        u = request.form.get("username", "")
        p = request.form.get("password", "")
        user = db.fetch_one("SELECT * FROM teachers WHERE username=%s AND password_hash=%s", (u, db.hash_pw(p)))
        if user:
            session["teacher"] = {"id": user["id"], "full_name": user["full_name"]}
            return redirect(url_for("teacher_panel"))
        flash("Invalid teacher credentials.", "danger")

    teacher = session.get("teacher")
    if not teacher:
        return render_template("teacher.html", active_page="teacher", teacher=None)

    active_tab = request.args.get("tab", "live")
    today_str = datetime.date.today().isoformat()

    assigned = db.fetch_all(
        """SELECT ta.class_id, c.class_name, d.name AS dept, s.name AS sem, dv.name AS div_name,
                  ta.subject_id, sub.subject_name
           FROM teacher_assignments ta
           JOIN classes c ON ta.class_id = c.id
           JOIN departments d ON c.department_id = d.id
           JOIN semesters s ON c.semester_id = s.id
           JOIN divisions dv ON c.division_id = dv.id
           JOIN subjects sub ON ta.subject_id = sub.id
           WHERE ta.teacher_id = %s""",
        (teacher["id"],),
    )

    active_sess = db.fetch_one(
        """SELECT s.*, c.class_name, sub.subject_name
           FROM attendance_sessions s
           JOIN classes c ON s.class_id = c.id
           JOIN subjects sub ON s.subject_id = sub.id
           WHERE s.teacher_id=%s AND s.status='Active'
           ORDER BY s.id DESC LIMIT 1""",
        (teacher["id"],),
    )
    live_rows = []
    live_stats = {"total": 0, "captured": 0, "pending": 0}
    if active_sess:
        live_rows = db.fetch_all(
            """SELECT st.id AS student_id, st.enrollment_no, st.full_name,
                      a.status AS att_status, COALESCE(a.confidence, 0.0) AS confidence
               FROM students st
               LEFT JOIN attendance a
                 ON a.student_id = st.id
                AND a.class_id = %s
                AND a.subject_id = %s
                AND a.attendance_date = %s
               WHERE st.class_id = %s
               ORDER BY st.enrollment_no""",
            (active_sess["class_id"], active_sess["subject_id"], active_sess["attendance_date"], active_sess["class_id"]),
        )
        live_stats["total"] = len(live_rows)
        live_stats["captured"] = sum(1 for r in live_rows if r["att_status"] == "Present")
        live_stats["pending"] = live_stats["total"] - live_stats["captured"]

    edit_assign = request.args.get("edit_assign", f"{assigned[0]['class_id']}|{assigned[0]['subject_id']}" if assigned else "")
    edit_date = request.args.get("edit_date", today_str)
    edit_rows = []
    if edit_assign and "|" in edit_assign:
        ec_id, es_id = map(int, edit_assign.split("|"))
        edit_rows = db.fetch_all(
            """SELECT a.id, s.enrollment_no, s.full_name, a.status, a.confidence
               FROM attendance a
               JOIN students s ON a.student_id = s.id
               WHERE a.class_id=%s AND a.subject_id=%s AND a.attendance_date=%s
               ORDER BY s.enrollment_no""",
            (ec_id, es_id, edit_date),
        )

    students_all = db.fetch_all("SELECT id, enrollment_no, full_name FROM students ORDER BY enrollment_no")
    sel_stu_id = request.args.get("student_id", str(students_all[0]["id"]) if students_all else "")
    stu_records = []
    stu_stats = {"total": 0, "present": 0, "pct": 0.0}
    if sel_stu_id:
        stu_records = db.fetch_all(
            """SELECT a.attendance_date AS Date, c.class_name AS Class, sub.subject_name AS Subject,
                      a.status AS Status, a.confidence AS Accuracy
               FROM attendance a
               JOIN classes c ON a.class_id = c.id
               JOIN subjects sub ON a.subject_id = sub.id
               WHERE a.student_id = %s
               ORDER BY a.attendance_date DESC""",
            (int(sel_stu_id),),
        )
        stu_stats["total"] = len(stu_records)
        stu_stats["present"] = sum(1 for r in stu_records if r["Status"] == "Present")
        stu_stats["pct"] = round((stu_stats["present"] / stu_stats["total"]) * 100, 1) if stu_stats["total"] else 0.0

    rep_assign = request.args.get("rep_assign", f"{assigned[0]['class_id']}|{assigned[0]['subject_id']}" if assigned else "")
    rep_period = request.args.get("rep_period", "Daily")
    rep_date_str = request.args.get("rep_date", today_str)
    ref_d = datetime.date.fromisoformat(rep_date_str)
    if rep_period == "Daily":
        start_d, end_d = ref_d, ref_d
    elif rep_period == "Weekly":
        start_d, end_d = ref_d - datetime.timedelta(days=6), ref_d
    else:
        start_d, end_d = ref_d.replace(day=1), ref_d

    rep_rows = []
    if rep_assign and "|" in rep_assign:
        rc_id, rs_id = map(int, rep_assign.split("|"))
        rep_rows = db.fetch_all(
            """SELECT s.enrollment_no AS Enrollment, s.full_name AS Name,
                      COUNT(a.id) AS Total_Classes,
                      SUM(CASE WHEN a.status='Present' THEN 1 ELSE 0 END) AS Present,
                      SUM(CASE WHEN a.status='Absent' THEN 1 ELSE 0 END) AS Absent,
                      ROUND(100.0 * SUM(CASE WHEN a.status='Present' THEN 1 ELSE 0 END) / COUNT(a.id), 2) AS Percentage
               FROM attendance a
               JOIN students s ON a.student_id = s.id
               WHERE a.class_id=%s AND a.subject_id=%s AND a.attendance_date BETWEEN %s AND %s
               GROUP BY s.id, s.enrollment_no, s.full_name
               ORDER BY s.enrollment_no""",
            (rc_id, rs_id, start_d, end_d),
        )

    return render_template(
        "teacher.html",
        active_page="teacher",
        teacher=teacher,
        active_tab=active_tab,
        assigned=assigned,
        active_sess=active_sess,
        live_rows=live_rows,
        live_stats=live_stats,
        today=today_str,
        edit_assign=edit_assign,
        edit_date=edit_date,
        edit_rows=edit_rows,
        students_all=students_all,
        sel_stu_id=sel_stu_id,
        stu_records=stu_records,
        stu_stats=stu_stats,
        rep_assign=rep_assign,
        rep_period=rep_period,
        rep_date_str=rep_date_str,
        start_d=start_d,
        end_d=end_d,
        rep_rows=rep_rows,
    )

@app.route("/teacher/start_session", methods=["POST"])
def teacher_start_session():
    teacher = session.get("teacher")
    if not teacher:
        return redirect(url_for("teacher_panel"))
    class_id, subject_id = request.form.get("assignment").split("|")
    att_date = request.form.get("att_date") or datetime.date.today().isoformat()
    lat = request.form.get("latitude")
    lon = request.form.get("longitude")
    radius = int(request.form.get("radius_meters") or 100)

    if not lat or not lon:
        flash("Please capture your classroom GPS location before starting the session.", "danger")
        return redirect(url_for("teacher_panel", tab="live"))

    db.execute(
        """INSERT INTO attendance_sessions
           (class_id, subject_id, teacher_id, attendance_date, status, latitude, longitude, radius_meters)
           VALUES (%s, %s, %s, %s, 'Active', %s, %s, %s)""",
        (int(class_id), int(subject_id), teacher["id"], att_date, float(lat), float(lon), radius),
    )
    flash(f"Attendance session started with {radius}m GPS geofence!", "success")
    return redirect(url_for("teacher_panel", tab="live"))

@app.route("/teacher/final_submit", methods=["POST"])
def teacher_final_submit():
    teacher = session.get("teacher")
    if not teacher:
        return redirect(url_for("teacher_panel"))
    session_id = int(request.form.get("session_id"))
    sess = db.fetch_one("SELECT * FROM attendance_sessions WHERE id=%s", (session_id,))
    if not sess:
        return redirect(url_for("teacher_panel"))

    present_ids = set(int(x) for x in request.form.getlist("present_ids"))
    students = db.fetch_all("SELECT id FROM students WHERE class_id=%s", (sess["class_id"],))

    records = []
    for s in students:
        sid = s["id"]
        existing = db.fetch_one(
            "SELECT status, confidence FROM attendance WHERE student_id=%s AND class_id=%s AND subject_id=%s AND attendance_date=%s",
            (sid, sess["class_id"], sess["subject_id"], sess["attendance_date"]),
        )
        auto_present = existing and existing["status"] == "Present"
        conf = float(existing["confidence"]) if existing else 0.0
        is_present = sid in present_ids
        status = "Present" if is_present else "Absent"
        manual_flag = 1 if (is_present != bool(auto_present)) else 0
        records.append((sid, sess["class_id"], sess["subject_id"], teacher["id"], sess["attendance_date"], status, conf, manual_flag))

    db.execute_many(
        """INSERT INTO attendance
           (student_id, class_id, subject_id, teacher_id, attendance_date, status, confidence, verified_manually)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
           ON DUPLICATE KEY UPDATE
             status=VALUES(status), confidence=VALUES(confidence), verified_manually=VALUES(verified_manually)""",
        records,
    )
    db.execute("UPDATE attendance_sessions SET status='Closed', closed_at=NOW() WHERE id=%s", (session_id,))
    flash("Final attendance submitted and session closed!", "success")
    return redirect(url_for("teacher_panel", tab="live"))

@app.route("/teacher/update_past", methods=["POST"])
def teacher_update_past():
    if not session.get("teacher"):
        return redirect(url_for("teacher_panel"))
    all_ids = request.form.getlist("all_att_ids")
    present_att_ids = set(request.form.getlist("present_att_ids"))
    for aid in all_ids:
        new_status = "Present" if aid in present_att_ids else "Absent"
        db.execute("UPDATE attendance SET status=%s, verified_manually=1 WHERE id=%s", (new_status, int(aid)))
    flash("Attendance records updated successfully!", "success")
    return redirect(url_for("teacher_panel", tab="edit", edit_assign=request.form.get("edit_assign"), edit_date=request.form.get("edit_date")))

@app.route("/teacher/report_csv")
def teacher_report_csv():
    if not session.get("teacher"):
        return redirect(url_for("teacher_panel"))
    rep_assign = request.args.get("rep_assign", "")
    start_d = request.args.get("start_d")
    end_d = request.args.get("end_d")
    rc_id, rs_id = map(int, rep_assign.split("|"))
    df = db.fetch_df(
        """SELECT s.enrollment_no AS Enrollment, s.full_name AS Name,
                  COUNT(a.id) AS Total_Classes,
                  SUM(CASE WHEN a.status='Present' THEN 1 ELSE 0 END) AS Present,
                  SUM(CASE WHEN a.status='Absent' THEN 1 ELSE 0 END) AS Absent,
                  ROUND(100.0 * SUM(CASE WHEN a.status='Present' THEN 1 ELSE 0 END) / COUNT(a.id), 2) AS Percentage
           FROM attendance a
           JOIN students s ON a.student_id = s.id
           WHERE a.class_id=%s AND a.subject_id=%s AND a.attendance_date BETWEEN %s AND %s
           GROUP BY s.id, s.enrollment_no, s.full_name
           ORDER BY s.enrollment_no""",
        (rc_id, rs_id, start_d, end_d),
    )
    return Response(
        df.to_csv(index=False),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=attendance_{start_d}_{end_d}.csv"},
    )

@app.route("/teacher/logout")
def teacher_logout():
    session.pop("teacher", None)
    return redirect(url_for("teacher_panel"))

# ==============================================================================
# 3. ADMIN PANEL
# ==============================================================================
@app.route("/admin", methods=["GET", "POST"])
def admin_panel():
    if request.method == "POST" and request.form.get("action") == "login":
        u = request.form.get("username", "")
        p = request.form.get("password", "")
        adm = db.fetch_one("SELECT * FROM admins WHERE username=%s AND password_hash=%s", (u, db.hash_pw(p)))
        if adm:
            session["admin"] = {"id": adm["id"], "full_name": adm["full_name"]}
            return redirect(url_for("admin_panel"))
        flash("Invalid admin credentials.", "danger")

    admin = session.get("admin")
    if not admin:
        return render_template("admin.html", active_page="admin", admin=None)

    active_tab = request.args.get("tab", "struct")

    if request.method == "POST":
        act = request.form.get("action")
        tab_redirect = request.form.get("tab", "struct")
        if act == "add_dept" and request.form.get("name"):
            db.execute("INSERT IGNORE INTO departments (name) VALUES (%s)", (request.form["name"].strip(),))
        elif act == "add_sem" and request.form.get("name"):
            db.execute("INSERT IGNORE INTO semesters (name) VALUES (%s)", (request.form["name"].strip(),))
        elif act == "add_div" and request.form.get("name"):
            db.execute("INSERT IGNORE INTO divisions (name) VALUES (%s)", (request.form["name"].strip(),))
        elif act == "add_class" and request.form.get("class_name"):
            db.execute(
                "INSERT IGNORE INTO classes (class_name, department_id, semester_id, division_id) VALUES (%s,%s,%s,%s)",
                (request.form["class_name"].strip(), request.form["dept_id"], request.form["sem_id"], request.form["div_id"]),
            )
        elif act == "add_subject" and request.form.get("subject_name"):
            db.execute(
                "INSERT INTO subjects (subject_name, department_id, semester_id) VALUES (%s,%s,%s)",
                (request.form["subject_name"].strip(), request.form["dept_id"], request.form["sem_id"]),
            )
        elif act == "add_teacher":
            db.execute(
                "INSERT INTO teachers (full_name, email, username, password_hash, department_id) VALUES (%s,%s,%s,%s,%s)",
                (request.form["full_name"], request.form["email"], request.form["username"], db.hash_pw(request.form["password"]), request.form.get("dept_id")),
            )
        elif act == "assign_teacher":
            db.execute(
                "INSERT IGNORE INTO teacher_assignments (teacher_id, class_id, subject_id) VALUES (%s,%s,%s)",
                (request.form["teacher_id"], request.form["class_id"], request.form["subject_id"]),
            )
        elif act == "update_student":
            sid = int(request.form["student_id"])
            if request.form.get("new_name", "").strip():
                db.execute("UPDATE students SET full_name=%s WHERE id=%s", (request.form["new_name"].strip(), sid))
            if request.form.get("new_email", "").strip():
                db.execute("UPDATE students SET email=%s WHERE id=%s", (request.form["new_email"].strip(), sid))
        elif act == "delete_student":
            db.execute("DELETE FROM students WHERE id=%s", (int(request.form["student_id"]),))
        flash("Updated successfully!", "success")
        return redirect(url_for("admin_panel", tab=tab_redirect))

    end_d = request.args.get("end_d", datetime.date.today().isoformat())
    start_d = request.args.get("start_d", (datetime.date.today() - datetime.timedelta(days=30)).isoformat())

    overall_rows = db.fetch_all(
        """SELECT a.attendance_date AS Date, d.name AS Department, c.class_name AS Class,
                  sub.subject_name AS Subject, s.enrollment_no AS Enrollment, s.full_name AS Student,
                  a.status AS Status, a.confidence AS Accuracy, t.full_name AS Teacher
           FROM attendance a
           JOIN students s ON a.student_id=s.id
           JOIN classes c ON a.class_id=c.id
           JOIN departments d ON c.department_id=d.id
           JOIN subjects sub ON a.subject_id=sub.id
           JOIN teachers t ON a.teacher_id=t.id
           WHERE a.attendance_date BETWEEN %s AND %s
           ORDER BY a.attendance_date DESC""",
        (start_d, end_d),
    )
    overall_total = len(overall_rows)
    overall_present = sum(1 for r in overall_rows if r["Status"] == "Present")
    overall_pct = round((overall_present / overall_total) * 100, 1) if overall_total else 0.0

    return render_template(
        "admin.html",
        active_page="admin",
        admin=admin,
        active_tab=active_tab,
        depts=db.fetch_all("SELECT * FROM departments ORDER BY name"),
        sems=db.fetch_all("SELECT * FROM semesters ORDER BY name"),
        divs=db.fetch_all("SELECT * FROM divisions ORDER BY name"),
        classes=db.fetch_all("SELECT c.id, c.class_name, d.name AS dept, s.name AS sem, dv.name AS division FROM classes c JOIN departments d ON c.department_id=d.id JOIN semesters s ON c.semester_id=s.id JOIN divisions dv ON c.division_id=dv.id"),
        subjects=db.fetch_all("SELECT sub.id, sub.subject_name, d.name AS dept, s.name AS sem FROM subjects sub JOIN departments d ON sub.department_id=d.id JOIN semesters s ON sub.semester_id=s.id"),
        teachers=db.fetch_all("SELECT id, full_name, email, username FROM teachers"),
        assignments=db.fetch_all("SELECT ta.id, t.full_name AS Teacher, c.class_name AS Class, sub.subject_name AS Subject FROM teacher_assignments ta JOIN teachers t ON ta.teacher_id=t.id JOIN classes c ON ta.class_id=c.id JOIN subjects sub ON ta.subject_id=sub.id"),
        students=db.fetch_all("SELECT s.id, s.enrollment_no, s.full_name, s.email, c.class_name, d.name AS dept FROM students s JOIN classes c ON s.class_id=c.id JOIN departments d ON s.department_id=d.id ORDER BY s.enrollment_no"),
        start_d=start_d,
        end_d=end_d,
        overall_rows=overall_rows,
        overall_total=overall_total,
        overall_present=overall_present,
        overall_pct=overall_pct,
    )

@app.route("/admin/report_csv")
def admin_report_csv():
    if not session.get("admin"):
        return redirect(url_for("admin_panel"))
    start_d = request.args.get("start_d")
    end_d = request.args.get("end_d")
    df = db.fetch_df(
        """SELECT a.attendance_date AS Date, d.name AS Department, c.class_name AS Class,
                  sub.subject_name AS Subject, s.enrollment_no AS Enrollment, s.full_name AS Student,
                  a.status AS Status, a.confidence AS Accuracy, t.full_name AS Teacher
           FROM attendance a
           JOIN students s ON a.student_id=s.id
           JOIN classes c ON a.class_id=c.id
           JOIN departments d ON c.department_id=d.id
           JOIN subjects sub ON a.subject_id=sub.id
           JOIN teachers t ON a.teacher_id=t.id
           WHERE a.attendance_date BETWEEN %s AND %s
           ORDER BY a.attendance_date DESC""",
        (start_d, end_d),
    )
    return Response(
        df.to_csv(index=False),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=overall_attendance_{start_d}_{end_d}.csv"},
    )

@app.route("/admin/logout")
def admin_logout():
    session.pop("admin", None)
    return redirect(url_for("admin_panel"))

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)