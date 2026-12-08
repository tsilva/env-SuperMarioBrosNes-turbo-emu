/* Preserve the Linux release's text offset within a 4 KiB page so changes
 * in read-only metadata do not slide the CPU interpreter across cache lines.
 */
SECTIONS
{
    .mario_text_alignment :
    {
        . = ALIGN(. - 0x700, 0x1000) + 0x700;
    }
}
INSERT BEFORE .text;
