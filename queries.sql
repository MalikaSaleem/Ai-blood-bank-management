-- Practice queries: paste one at a time into the SQL tab
-- 1. Stock by blood group
SELECT grp, COUNT(*) AS units FROM units
WHERE status = 'available' AND collected > date('now', '-42 days') GROUP BY grp;
-- 2. Donors in Lahore
SELECT name, grp, last_donation FROM donors WHERE city = 'Lahore' ORDER BY grp;
-- 3. Donors past the 90-day gap (or never donated)
SELECT name, grp, city FROM donors
WHERE last_donation IS NULL OR last_donation <= date('now', '-90 days');
-- 4. Units used in the last 30 days
SELECT grp, SUM(qty) AS used FROM usage
WHERE day >= date('now', '-30 days') GROUP BY grp ORDER BY used DESC;
-- 5. Expired units still marked available
SELECT id, grp, collected FROM units
WHERE status = 'available' AND collected <= date('now', '-42 days');
