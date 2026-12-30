// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// The display: a full-screen dashboard on a terminal, plain lines otherwise. The test's monitor thread draws it
// once a second and nothing else happens for it, so it does not disturb the test. The terminal is restored on
// every way out, including a crash. Nothing of the result exists only on the alternate screen.
#pragma once

#include "status.hpp"

#include <string>
#include <vector>

struct UiStyle {
    bool utf8 = true;    // box and block characters; ASCII otherwise
    bool color = true;   // red for errors
};

// One frame of at most `rows` lines of at most `cols` cells (no line end after the last one). `events` are log
// lines, newest last. Below 60 x 16 it is a compact form.
std::string ui_render(const Status &st, const std::vector<std::string> &events, int cols, int rows, const UiStyle &style);

class Ui {
public:
    ~Ui();
    // Opens the dashboard when stdout is a terminal and `plain` is false; otherwise the log's echoed lines are the display.
    void start(bool plain);
    bool dashboard() const { return active_; }
    void draw(const Status &st);   // does nothing without the dashboard
    void stop();                   // back to the normal screen, then the error lines kept meanwhile

private:
    bool active_ = false;
    UiStyle style_;
};

// A test that cannot start: the line goes to the log, the display closes (ui may be null), then the line goes to
// stderr, where it stays visible.
void setup_error(Ui *ui, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
