#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
#
# changelog-notes.sh: the release notes of one version, out of CHANGELOG.md.
#
#   tools/changelog-notes.sh TAG [CHANGELOG]      e.g. tools/changelog-notes.sh v0.1.0-rc1
#
# Prints the section under the heading "## VERSION ..." (a candidate such as 0.1.0-rc1 may use the section of
# 0.1.0) and fails when there is none or it is empty: the release workflow must not post an empty or a wrong
# text. A final version also needs its date in the heading ("## 0.1.0 (2026-12-20)"), because the changelog
# is where a reader sees when it was released: set the date, then tag.
#
# A paragraph and a list item leave as one line each: GitHub shows every line break of a release text as a
# break (in a Markdown file it does not), so the changelog's wrapped lines would end in the middle of the page.

set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    sed -n '5,7p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
fi
version=${1#v}
changelog=${2:-CHANGELOG.md}
[ -r "$changelog" ] || { echo "changelog-notes: cannot read $changelog" >&2; exit 1; }

# section VERSION: the heading line, then the body without the blank lines around it; nothing if no heading.
section() {
    awk -v want="$1" '
        /^## / { if (found) exit; split(substr($0, 4), w, " "); if (w[1] == want) { found = 1; print; next } }
        found { body[++n] = $0 }
        END {
            first = 1; while (first <= n && body[first] ~ /^[ \t]*$/) first++
            last = n;  while (last >= first && body[last] ~ /^[ \t]*$/) last--
            for (i = first; i <= last; i++) print body[i]
        }' "$changelog"
}

text=$(section "$version")
if [ -z "$text" ] && [ "${version%%-*}" != "$version" ]; then
    text=$(section "${version%%-*}")             # a candidate: the section of the version it leads to
fi
[ -n "$text" ] || { echo "changelog-notes: $changelog has no section '## $version'" >&2; exit 1; }

heading=${text%%$'\n'*}
body=${text#"$heading"}
if [ -z "${body//[[:space:]]/}" ]; then
    echo "changelog-notes: the section '$heading' of $changelog is empty" >&2
    exit 1
fi
if [ "${version%%-*}" = "$version" ] && ! [[ $heading =~ [0-9]{4}-[0-9]{2}-[0-9]{2} ]]; then
    echo "changelog-notes: '$heading' has no date; a final release needs one, e.g. '## $version ($(date -u +%F))'" >&2
    exit 1
fi
# unwrap: joins the lines of a paragraph and of a list item. Headings, blank lines, table rows and fenced code
# stay as they are.
unwrap() {
    awk '
        function out() { if (held) print text; held = 0 }
        /^[ \t]*```/ { out(); print; fenced = !fenced; next }
        fenced || /^[ \t]*$/ || /^#/ || /^[ \t]*[|]/ { out(); print; next }
        /^[ \t]*([-*+]|[0-9]+[.)])[ \t]/ { out(); text = $0; held = 1; next }
        held { sub(/^[ \t]+/, ""); text = text " " $0; next }
        { text = $0; held = 1 }
        END { out() }'
}
printf '%s\n' "${body#$'\n'}" | unwrap
