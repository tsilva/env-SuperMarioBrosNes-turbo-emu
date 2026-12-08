/* Keep the two hot CPU routines at the page offsets used by Mario 0.7.8.
 * Separate sections make their placement independent of the renderer's size.
 */
SECTIONS
{
    .mario_cpu_decode (ALIGN(. - 0x740, 0x1000) + 0x740) :
    {
        *(.text.mario_cpu_decode)
    }
    .mario_frame_loop (ALIGN(. - 0x820, 0x1000) + 0x820) :
    {
        *(.text.mario_frame_loop)
    }
}
INSERT BEFORE .text;
